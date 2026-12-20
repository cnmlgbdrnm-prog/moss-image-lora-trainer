"""NF4 测试工具:模拟 bnb Params4bit/Linear4bit 的搬运与反量化契约(不依赖 bnb)。

职责:nf4_fakes 只复刻 bnb 0.49.2 的「搬运契约」——Params4bit 的 data 是打包
4-bit 码、quant_state 伴生、to(device) 同步二者(bnb 源码 modules.py:341 语义),
以及 Linear4bit.forward 实时反量化(matmul_4bit 语义)。不模拟真实量化数学,
测试只关心我们代码对契约的处理(识别/整体搬运/注入后 forward 不变),真 bnb
只由 opt-in 冒烟脚本覆盖。
副作用:`install_fake_bnb()` 临时改写 `sys.modules`；用完必须调
`remove_fake_bnb()`（或用例 tearDown）清掉，否则后续 import 真实 bnb 家族的
测试（如 PEFT 的 `find_spec`）会读到没有 `__spec__` 的假模块而报错。
"""

import sys
import types

import torch


_SAVED_MODULES = None


def _snapshot_bnb_modules():
    """首次注入前快照整个 bitsandbytes 家族，remove 时按原样恢复。

    只弹顶层包会留下先前导入的真实子模块；再次 import 顶层包时这些子模块
    命中缓存，不再绑定到新包对象上（如缺 optim），或在重复执行 _ops 时
    重复注册 torch.library 算子。快照并恢复真实模块可同时避开这两种破坏。
    """
    global _SAVED_MODULES
    if _SAVED_MODULES is None:
        _SAVED_MODULES = {
            name: module
            for name, module in sys.modules.items()
            if name == "bitsandbytes" or name.startswith("bitsandbytes.")
        }


def install_fake_bnb():
    """向 sys.modules 注入假 bitsandbytes（成功路径驱动 bnb_api）。幂等。"""
    _snapshot_bnb_modules()
    nn_mod = types.ModuleType("bitsandbytes.nn")
    nn_mod.Linear4bit = FakeLinear4bit
    nn_mod.Params4bit = FakeParams4bit
    fq = types.ModuleType("bitsandbytes.functional")
    fq.QuantState = FakeQuantState
    fq.quantize_4bit = _fake_quantize_4bit
    bnb_mod = types.ModuleType("bitsandbytes")
    bnb_mod.nn = nn_mod
    bnb_mod.functional = fq
    sys.modules["bitsandbytes"] = bnb_mod
    sys.modules["bitsandbytes.nn"] = nn_mod
    sys.modules["bitsandbytes.functional"] = fq


def remove_fake_bnb():
    """恢复 install_fake_bnb 注入前的 bitsandbytes 家族；幂等，可安全重复调用。"""
    global _SAVED_MODULES
    if _SAVED_MODULES is None:
        # 未注入过假模块：不能碰真实 bitsandbytes 家族，否则后续 import 会
        # 重复执行 _ops 并重复注册 torch.library 算子。
        return
    for name in [key for key in sys.modules if key == "bitsandbytes" or key.startswith("bitsandbytes.")]:
        sys.modules.pop(name, None)
    sys.modules.update(_SAVED_MODULES)
    _SAVED_MODULES = None


def _fake_quantize_4bit(weight, blocksize=None, compress_statistics=False,
                        quant_type="fp4", quant_storage=torch.uint8):
    """假 quantize_4bit：占位码 + 记录 shape 的 FakeQuantState。"""
    return torch.zeros(4, dtype=torch.uint8), FakeQuantState(shape=tuple(weight.shape))


class FakeParams4bit(torch.nn.Parameter):
    """模拟 bnb Params4bit:data=4-bit 码、quant_state 伴生、to(device) 同步二者。

    构造器签名与 bnb 0.49.2 Params4bit.__new__ 对齐(见 modules.py:185-236);
    bnb_quantized 保持 True;quant_state 跟随迁移(与 bnb Params4bit.to 的
    else 分支一致,见 modules.py:341-356)。
    """

    def __new__(cls, data=None, requires_grad=False, quant_state=None, blocksize=None,
                compress_statistics=True, quant_type="fp4", quant_storage=torch.uint8,
                module=None, bnb_quantized=False):
        if data is None:
            data = torch.empty(0)
        self = super().__new__(cls, data, requires_grad=requires_grad)
        self.blocksize = blocksize or 64
        self.compress_statistics = compress_statistics
        self.quant_type = quant_type
        self.quant_state = quant_state
        self.quant_storage = quant_storage
        self.bnb_quantized = bnb_quantized
        self.data = data
        self.module = module
        return self

    def to(self, device, *args, **kwargs):
        # 注意:torch.Tensor.to 对 Parameter 子类返回普通 Tensor,会丢失
        # Parameter 身份;此处按 bnb Params4bit.to 语义手工重建同类型，
        # 并像真实 bnb 一样先原地迁移 quant_state 张量。
        if self.quant_state is not None and hasattr(self.quant_state, "to"):
            self.quant_state.to(device)
        data = self.data.to(device, *args, **kwargs)
        out = FakeParams4bit(
            data, requires_grad=self.requires_grad, quant_state=self.quant_state,
            blocksize=self.blocksize, compress_statistics=self.compress_statistics,
            quant_type=self.quant_type, quant_storage=self.quant_storage, bnb_quantized=True,
        )
        return out


class FakeQuantState:
    """模拟 bnb QuantState：from_dict 回读 shape/嵌入信息，to(device) 原地迁移张量。"""

    def __init__(self, shape=(4, 4)):
        self.absmax = torch.ones(1)
        self.shape = shape
        self.blocksize = 64
        self.quant_type = "nf4"
        self.dtype = torch.bfloat16
        self.nested = False
        self.code = torch.tensor([1.0] * 16)

    def to(self, device):
        """对齐真实 QuantState.to：原地替换 absmax/code 的设备。"""
        self.absmax = self.absmax.to(device)
        self.code = self.code.to(device)

    @classmethod
    def from_dict(cls, qs_dict, device):
        # 严格校验键布局:与 bnb as_dict(packed=True) 契约对齐——loader strip 出
        # 的前缀必须含 quant_state.bitsandbytes__nf4(非张量状态);手写单前缀
        # 布局(qs key 为裸 bitsandbytes__nf4)真实 bnb 会拒收,让 fake 同样拒绝
        # 以拦住布局回归。
        if "quant_state.bitsandbytes__nf4" not in qs_dict:
            raise ValueError(
                "quant_state 键布局不合法:缺少 'quant_state.bitsandbytes__nf4'" +
                f" (收到: {sorted(qs_dict)})"
            )
        return cls(shape=(4, 4))

    def as_dict(self, packed=False):
        return {
            "absmax": self.absmax,
            "quant_map": self.code,
            "quant_state.bitsandbytes__nf4": torch.zeros(2, dtype=torch.int64),
        }


class FakeLinear4bit(torch.nn.Module):
    """模拟 bnb Linear4bit.forward:反量化(此处直接按 data 计算)后 bf16 线性。

    真实 bnb:weight.data 是打包码,forward 每步 dequantize_4bit → F.linear;
    此处 data 直接保存 bf16 权重,测试只关心搬运契约不关心真码。weight 类型是
    FakeParams4bit,保证 is_params4bit_weight 特征命中。
    """

    def __init__(self, in_features, out_features, bias=False, compute_dtype=None,
                 compress_statistics=True, quant_type="nf4", quant_storage=torch.uint8, **kwargs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = FakeParams4bit(
            torch.randn(out_features, in_features, dtype=torch.bfloat16),
            quant_state=FakeQuantState(shape=(out_features, in_features)),
            blocksize=64, quant_type="nf4", quant_storage=torch.uint8, bnb_quantized=True,
        )

    def forward(self, x):
        w = self.weight.data.to(x.dtype)
        return x @ w.t()
