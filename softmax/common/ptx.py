import ctypes
from pathlib import Path
import re

import torch
from cuda.bindings import driver


# Both native kernels hard-code this block size for their shared-memory reduction.
THREADS = 256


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
        """Return run(x): one block of THREADS threads per row, on PyTorch's current stream."""

        def run(x):
            rows, cols = x.shape
            out = torch.empty_like(x)
            if not rows or not cols:
                return out
            values = (
                ctypes.c_uint64(x.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
            )
            arguments = (ctypes.c_void_p * len(values))(
                *(ctypes.addressof(value) for value in values)
            )
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                checked(driver.cuLaunchKernel(
                    self.function, rows, 1, 1, THREADS, 1, 1, 0,
                    driver.CUstream(stream.cuda_stream), ctypes.addressof(arguments), 0,
                ))
            return out

        return run
