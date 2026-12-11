import ctypes
from pathlib import Path
import re

import torch
from cuda.bindings import driver


# Both native kernels hard-code this tile: a 16x16 block of threads computes a
# 16x16 output tile for OC_TILE output channels of one image.
TILE = 16
OC_TILE = 4


def checked(result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA Driver API failed: {status}")
    return values[0] if len(values) == 1 else tuple(values)


class PtxKernel:
    def __init__(self, filename, device):
        self.device = torch.device(device)
        path = Path(filename).resolve()
        names = re.findall(r"\.entry\s+([$\w.]+)\s*\(", path.read_text())
        if len(names) != 1:
            raise ValueError(f"Expected one PTX kernel entry in {path}; found {names}.")
        with torch.cuda.device(self.device):
            checked(driver.cuInit(0))
            torch.cuda.current_stream(self.device)
            self.module = checked(driver.cuModuleLoad(str(path).encode()))
            self.function = checked(driver.cuModuleGetFunction(self.module, names[0].encode()))

    def bind(self):
        """Return run(x, weight, bias) that launches the kernel on PyTorch's current stream."""

        def run(x, weight, bias):
            n, c, h, w = x.shape
            oc = weight.shape[0]
            out = torch.empty((n, oc, h, w), device=x.device, dtype=x.dtype)
            if not out.numel():
                return out
            values = (
                ctypes.c_uint64(x.data_ptr()),
                ctypes.c_uint64(weight.data_ptr()),
                ctypes.c_uint64(bias.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(n),
                ctypes.c_int32(c),
                ctypes.c_int32(oc),
                ctypes.c_int32(h),
                ctypes.c_int32(w),
            )
            arguments = (ctypes.c_void_p * len(values))(
                *(ctypes.addressof(value) for value in values)
            )
            groups = (oc + OC_TILE - 1) // OC_TILE
            grid = ((w + TILE - 1) // TILE, (h + TILE - 1) // TILE, n * groups)
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                checked(driver.cuLaunchKernel(
                    self.function, *grid, TILE, TILE, 1, 0,
                    driver.CUstream(stream.cuda_stream), ctypes.addressof(arguments), 0,
                ))
            return out

        return run
