"""krea2_offloader 合同测试:bf16 路径回归 + Params4bit 整体搬运语义。

行为不变量(用户可见):启用块交换的模型,其前向输出与未启用交换时逐位一致
(delta=0);Params4bit 权重交换后 bnb_quantized=True 且 quant_state 伴生不减;
训练模式(backward hooks)下反向可完成且梯度有限；CUDA 配对交换复用同一 GPU 槽位
与 pinned CPU 槽位，quant_state 张量跟随权重设备迁移。
测试约束:不依赖 GPU(可无卡运行,参数化 CUDA 可用时),只测契约不测量化数学。
"""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "data" / "training-scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.krea2_offloader import (  # noqa: E402
    ModelOffloader,
    is_params4bit_weight,
    swap_weight_devices_no_cuda,
    weighs_to_device,
)
from nf4_fakes import FakeLinear4bit  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tiny_block_net(num_blocks=4, dim=16, with_fake_first=False):
    """构造 N 个线性块;with_fake_first=True 时块 0 的内层 Linear 换成 FakeLinear4bit。"""
    blocks = nn.ModuleList()
    for i in range(num_blocks):
        layer = FakeLinear4bit(dim, dim) if (with_fake_first and i == 0) else nn.Linear(dim, dim, dtype=torch.bfloat16)
        blocks.append(nn.Sequential(layer))
    return blocks


def _nf4_block_net(num_blocks=4, dim=16):
    """构造全部由 FakeLinear4bit 组成的块，用于覆盖 Params4bit 槽位复用分支。"""
    return nn.ModuleList([nn.Sequential(FakeLinear4bit(dim, dim)) for _ in range(num_blocks)])


def _forward_all(blocks, x):
    for block in blocks:
        x = block(x)
    return x


def _offloaded_forward(blocks, offloader, x):
    """按训练循环的 wait/submit 节奏逐块 forward(与 krea2_mmdit.forward 同构)。"""
    for index in range(len(blocks)):
        offloader.wait_for_block(index)
        x = blocks[index](x)
        offloader.submit_move_blocks(blocks, index)
    return x


class TestParams4bitSwap(unittest.TestCase):
    def test_swap_roundtrip_forward_delta_zero(self):
        """不变量:Params4bit 权重经 offloader 换出/换入后,forward 输出与不换时逐位一致。"""
        with self.subTest(device=str(DEVICE)):
            x = torch.randn(3, 16, dtype=torch.bfloat16, device=DEVICE)
            ref = _tiny_block_net(with_fake_first=True).to(DEVICE)
            ref_x = _forward_all(ref, x)
            # 拷贝同权重网络,经 offloader 交换
            cand = _tiny_block_net(with_fake_first=True).to(DEVICE)
            cand.load_state_dict(ref.state_dict())
            off = ModelOffloader(cand, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(cand)
            cand_x = _offloaded_forward(cand, off, x)
            delta = float((ref_x - cand_x).abs().max())
            self.assertAlmostEqual(delta, 0.0, places=6, msg=f"交换改变输出, delta={delta}")

    def test_swap_keeps_quant_state_pair(self):
        """换入后 bnb_quantized=True 且 quant_state 仍伴生(整体搬运语义)。"""
        with self.subTest(device=str(DEVICE)):
            cand = _tiny_block_net(with_fake_first=True).to(DEVICE)
            off = ModelOffloader(cand, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(cand)
            # 每块都对 FakeLinear4bit 的权重断言契约保持
            for block in cand:
                for module in block.modules():
                    if isinstance(module, FakeLinear4bit):
                        w = module.weight
                        self.assertTrue(is_params4bit_weight(w), "bnb 特征应保持")
                        self.assertIsNotNone(w.quant_state)

    def test_swap_bf16_forward_delta_zero(self):
        """回归:bf16 权重路径交换后 forward 与不换时一致。"""
        with self.subTest(device=str(DEVICE)):
            x = torch.randn(3, 16, dtype=torch.bfloat16, device=DEVICE)
            ref = _tiny_block_net().to(DEVICE)
            ref_x = _forward_all(ref, x)
            cand = _tiny_block_net().to(DEVICE)
            cand.load_state_dict(ref.state_dict())
            off = ModelOffloader(cand, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(cand)
            cand_x = _offloaded_forward(cand, off, x)
            delta = float((ref_x - cand_x).abs().max())
            self.assertAlmostEqual(delta, 0.0, places=6, msg=f"bf16 交换改变输出, delta={delta}")

    def test_train_mode_backward_completes(self):
        """训练模式(backward hooks)下反向可完成:梯度流动且有限,无 OOM/死锁。

        与真实 LoRA 训练语义一致:基础权重全部冻结(offloader 只轮换冻结权重),
        可训练叶子(输入 x)的梯度即梯度流动证明。
        """
        with self.subTest(device=str(DEVICE)):
            blocks = _tiny_block_net(with_fake_first=True).to(DEVICE)
            for p in blocks.parameters():
                p.requires_grad_(False)  # 基础权重冻结(训练入口行为)
            off = ModelOffloader(blocks, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(blocks)
            x = torch.randn(3, 16, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
            y = _offloaded_forward(blocks, off, x)
            loss = (y**2).mean()
            loss.backward()
            self.assertIsNotNone(x.grad, "梯度应流动到可训练叶子")
            self.assertTrue(torch.isfinite(x.grad).all(), "梯度应有限")


def _train_step(blocks, offloader, x):
    """训练循环节奏的一步 forward+backward(与 krea2_train_network 同构)。"""
    y = _offloaded_forward(blocks, offloader, x)
    loss = (y**2).mean()
    loss.backward()
    return loss


class TestMultiRoundSwap(unittest.TestCase):
    """跨步不变量:forward→backward→forward 两轮后输出仍与未交换基准一致。

    红灯依据:单轮 delta=0 无法拦截 swap pass-1 把"换入块"权重写进"换出块"
    槽位的错误——换出块的权重在其被换出消费之后才被再次需要,单轮测试时
    每块都先消费后污染;第二轮 forward 直接暴露被污染权重。
    """

    def test_bf16_two_rounds_delta_zero(self):
        with self.subTest(device=str(DEVICE)):
            torch.manual_seed(0)
            ref = _tiny_block_net().to(DEVICE)
            x = torch.randn(3, 16, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
            ref_out = _forward_all(ref, x)
            cand = _tiny_block_net().to(DEVICE)
            cand.load_state_dict(ref.state_dict())
            cand.train()
            off = ModelOffloader(cand, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(cand)
            x1 = x.detach().requires_grad_(True)
            _train_step(cand, off, x1)
            y2 = _offloaded_forward(cand, off, x.detach())
            self.assertTrue(torch.isfinite(y2).all(), "第二轮输出必须有限")
            delta = float((ref_out.detach() - y2).abs().max())
            self.assertAlmostEqual(delta, 0.0, places=6, msg=f"第二轮交换改变输出(权重被污染), delta={delta}")

    def test_params4bit_two_rounds_delta_zero(self):
        with self.subTest(device=str(DEVICE)):
            torch.manual_seed(0)
            ref = _tiny_block_net(with_fake_first=True).to(DEVICE)
            x = torch.randn(3, 16, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
            ref_out = _forward_all(ref, x)
            cand = _tiny_block_net(with_fake_first=True).to(DEVICE)
            cand.load_state_dict(ref.state_dict())
            cand.train()
            off = ModelOffloader(cand, 2, DEVICE, supports_backward=True, debug=False)
            off.prepare_block_devices_before_forward(cand)
            x1 = x.detach().requires_grad_(True)
            _train_step(cand, off, x1)
            y2 = _offloaded_forward(cand, off, x.detach())
            self.assertTrue(torch.isfinite(y2).all(), "第二轮输出必须有限")
            delta = float((ref_out.detach() - y2).abs().max())
            self.assertAlmostEqual(delta, 0.0, places=6, msg=f"NF4 第二轮交换改变输出(权重被污染), delta={delta}")


class TestWeightProxyModules(unittest.TestCase):
    """LoRA 包装把 weight 暴露成代理属性；搬运必须跳过它、只搬内层注册权重。"""

    def _proxy_block(self):
        class ProxyWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            @property
            def weight(self):
                return self.base.weight

        return nn.Sequential(ProxyWrapper(nn.Linear(4, 4)))

    def test_weighs_to_device_skips_weight_proxy(self):
        block = self._proxy_block()
        weighs_to_device(block, torch.device("cpu"))
        self.assertIsInstance(block[0].weight, nn.Parameter)

    def test_no_cuda_swap_accepts_weight_proxy(self):
        block_to_cpu = self._proxy_block()
        block_to_cuda = self._proxy_block()
        block_to_cuda[0].base.weight.data.copy_(torch.randn_like(block_to_cuda[0].base.weight))
        cuda_weight = block_to_cuda[0].weight.detach().clone()
        cpu_weight = block_to_cpu[0].weight.detach().clone()
        swap_weight_devices_no_cuda(torch.device("cpu"), block_to_cpu, block_to_cuda)
        # no_cuda 版是纯搬运：同设备 .to("cpu") 不复制存储，两侧数值都不得被覆盖。
        torch.testing.assert_close(block_to_cpu[0].weight, cpu_weight, rtol=0, atol=0)
        torch.testing.assert_close(block_to_cuda[0].weight, cuda_weight, rtol=0, atol=0)
        self.assertIsNot(block_to_cpu[0].weight, block_to_cuda[0].weight)


class TestSwapStreamReuse(unittest.TestCase):
    def test_offloader_reuses_one_cuda_stream(self):
        """不变量：同一 offloader 复用同一条搬运流，避免 allocator 按新流分池。"""
        if DEVICE.type != "cuda":
            self.skipTest("CUDA 不可用")
        blocks = _tiny_block_net(num_blocks=4).to(DEVICE)
        off = ModelOffloader(blocks, 2, DEVICE, supports_backward=True, debug=False)
        first = off._get_swap_stream()
        second = off._get_swap_stream()
        self.assertIs(first, second)


class TestNf4SlotReuse(unittest.TestCase):
    """CUDA 配对 Params4bit 交换复用槽位，且 quant_state 跟随权重设备迁移。"""

    def test_reuses_gpu_slot_pinned_buffer_and_moves_quant_state(self):
        if DEVICE.type != "cuda":
            self.skipTest("CUDA 不可用")
        torch.manual_seed(3)
        blocks = _nf4_block_net(num_blocks=4, dim=16).to(DEVICE)
        off = ModelOffloader(blocks, 1, DEVICE, supports_backward=True, debug=False)
        off.prepare_block_devices_before_forward(blocks)
        x = torch.randn(3, 16, device=DEVICE, dtype=torch.bfloat16)
        snapshots = []
        for _ in range(2):
            x_input = x.clone().requires_grad_(True)
            output = _offloaded_forward(blocks, off, x_input)
            output.square().mean().backward()
            self.assertIsNotNone(x_input.grad)
            gpu_ptrs = {index: block[0].weight.data.data_ptr() for index, block in enumerate(blocks) if block[0].weight.data.is_cuda}
            buffers = {
                index: id(block[0]._nf4_pinned_cpu_buf) for index, block in enumerate(blocks) if getattr(block[0], "_nf4_pinned_cpu_buf", None) is not None
            }
            for block in blocks:
                weight = block[0].weight
                expected_device = "cuda" if weight.data.is_cuda else "cpu"
                self.assertEqual(weight.quant_state.absmax.device.type, expected_device)
                self.assertEqual(weight.quant_state.code.device.type, expected_device)
            snapshots.append((gpu_ptrs, buffers))
        self.assertEqual(snapshots[0][0], snapshots[1][0], "GPU 槽位必须在跨步交换后保持同一地址")
        self.assertEqual(snapshots[0][1], snapshots[1][1], "pinned CPU 槽位必须复用同一张量")
        self.assertEqual(set(snapshots[0][1]), {0, 3})
        self.assertEqual(blocks[3][0].weight.data.data_ptr(), blocks[3][0]._nf4_pinned_cpu_buf.data_ptr())
        self.assertNotEqual(blocks[0][0].weight.data.data_ptr(), blocks[0][0]._nf4_pinned_cpu_buf.data_ptr())


class TestIsParams4bitWeight(unittest.TestCase):
    def test_detects_fake(self):
        self.assertTrue(is_params4bit_weight(FakeLinear4bit(4, 4).weight))

    def test_rejects_plain_linear_weight(self):
        self.assertFalse(is_params4bit_weight(nn.Linear(4, 4).weight))

    def test_rejects_plain_tensor(self):
        self.assertFalse(is_params4bit_weight(torch.randn(2)))


if __name__ == "__main__":
    unittest.main()
