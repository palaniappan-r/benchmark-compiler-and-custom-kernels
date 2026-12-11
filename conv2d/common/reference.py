import torch
import torch.nn.functional as F


def conv_reference(x, weight, bias):
    """3x3 convolution, stride 1, padding 1, one group, then bias and ReLU, as one forward block."""
    return F.conv2d(x, weight, bias, padding=1).relu()


def expected_output(x, weight, bias):
    """Evaluate the same block in FP64 on the CPU and round to FP32."""
    cpu = [t.detach().cpu().double() for t in (x, weight, bias)]
    return conv_reference(*cpu).float()


def disable_tf32():
    """Keep FP32 convolutions and matmuls in IEEE FP32 on every backend."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
