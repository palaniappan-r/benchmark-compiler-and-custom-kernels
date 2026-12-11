import ctypes
from pathlib import Path
import re

import torch
from cuda.bindings import driver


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
        self.cooperative = names[0] == "rsmt_cooperative"
        with torch.cuda.device(self.device):
            checked(driver.cuInit(0))
            torch.cuda.current_stream(self.device)
            self.module = checked(driver.cuModuleLoad(str(path).encode()))
            self.function = checked(driver.cuModuleGetFunction(self.module, names[0].encode()))

    def bind(self, table, tensors):
        if self.cooperative and table.degree != 9:
            raise ValueError("The cooperative CUDA kernel requires nine-pin nets.")
        offsets, counts, coefficients = tensors
        block = 32 if self.cooperative else 128

        def run(pins):
            batch = pins.shape[0]
            out = torch.empty(batch, device=pins.device, dtype=torch.int64)
            if not batch:
                return out
            values = (
                ctypes.c_uint64(pins.data_ptr()),
                ctypes.c_uint64(offsets.data_ptr()),
                ctypes.c_uint64(counts.data_ptr()),
                ctypes.c_uint64(coefficients.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(batch),
                ctypes.c_int32(table.degree),
                ctypes.c_int32(table.groups),
            )
            arguments = (ctypes.c_void_p * len(values))(
                *(ctypes.addressof(value) for value in values)
            )
            grid = batch if self.cooperative else (batch + block - 1) // block
            with torch.cuda.device(self.device):
                stream = torch.cuda.current_stream(self.device)
                checked(driver.cuLaunchKernel(
                    self.function, grid, 1, 1,
                    block, 1, 1, 0, driver.CUstream(stream.cuda_stream),
                    ctypes.addressof(arguments), 0,
                ))
            return out

        return run
