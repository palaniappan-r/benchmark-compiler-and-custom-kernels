import torch
import triton
import triton.language as tl


BLOCK_PIXELS = 128
BLOCK_CHANNELS = 16


@triton.jit
def _conv3x3_bias_relu(
    x, weight, bias, out, C, OC, H, W,
    BLOCK_P: tl.constexpr, BLOCK_OC: tl.constexpr,
):
    # Each program computes BLOCK_OC output channels for BLOCK_P neighboring output
    # pixels of one image, so every input pixel it loads is reused across channels.
    pixel = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    channel = tl.program_id(1) * BLOCK_OC + tl.arange(0, BLOCK_OC)
    n = tl.program_id(2).to(tl.int64)
    inside = pixel < H * W
    valid_channel = channel < OC
    row = pixel // W
    col = pixel % W

    # FP32 multiply-adds on CUDA cores, not tl.dot, so no TF32 rounding is involved.
    acc = tl.zeros((BLOCK_OC, BLOCK_P), dtype=tl.float32)
    for c in tl.range(0, C):
        image = x + (n * C + c) * H * W
        taps = weight + (channel * C + c) * 9
        for kh in tl.static_range(3):
            r = row + (kh - 1)
            for kw in tl.static_range(3):
                q = col + (kw - 1)
                load = inside & (r >= 0) & (r < H) & (q >= 0) & (q < W)
                pixels = tl.load(image + r * W + q, load, other=0.0)
                w = tl.load(taps + (kh * 3 + kw), valid_channel, other=0.0)
                acc += w[:, None] * pixels[None, :]

    b = tl.load(bias + channel, valid_channel, other=0.0)
    acc = tl.maximum(acc + b[:, None], 0.0)
    target = out + (n * OC + channel[:, None]) * H * W + pixel[None, :]
    tl.store(target, acc, valid_channel[:, None] & inside[None, :])


def make_runner():
    def run(x, weight, bias):
        n, c, h, w = x.shape
        oc = weight.shape[0]
        out = torch.empty((n, oc, h, w), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(h * w, BLOCK_PIXELS), triton.cdiv(oc, BLOCK_CHANNELS), n)
        _conv3x3_bias_relu[grid](
            x, weight, bias, out, c, oc, h, w, BLOCK_PIXELS, BLOCK_CHANNELS, num_warps=4,
        )
        return out

    return run
