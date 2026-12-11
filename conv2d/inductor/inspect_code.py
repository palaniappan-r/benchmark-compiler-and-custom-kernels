"""Record what TorchInductor generates for one conv2d case (outside any timed run).

Writes the generated wrapper and kernels to <out>/inductor_<case>.py and a short summary
to <out>/inductor_<case>.txt: convolution library calls, generated Triton kernels, and
whether bias and ReLU run in the same kernel.
"""

import argparse
from pathlib import Path
import re
import sys

import torch
from torch._inductor.utils import run_and_get_code

from conv2d.common.reference import disable_tf32
from conv2d.inductor.backend import make_runner
from conv2d.testcases.cases import CASES, TIMING_SEED, random_inputs


def summarize(code):
    library_calls = sorted(set(re.findall(r"(extern_kernels\.\w+|aten\.\w+(?:\.\w+)?)\(", code)))
    kernels = sorted(set(re.findall(r"def (triton_\w+)\(", code)))
    conv_calls = re.findall(r"extern_kernels\.convolution\((.*?)\)\n", code)
    bias_in_library = any(re.search(r"bias=(?!None)\w", call) for call in conv_calls)
    relu_kernels = [name for name in kernels if "relu" in name]
    lines = [
        f"Library calls: {', '.join(library_calls) or 'none'}",
        f"Generated Triton kernels: {', '.join(kernels) or 'none'}",
        f"Bias passed to the convolution library call: {'yes' if bias_in_library else 'no'}",
        f"Kernels that apply ReLU: {', '.join(relu_kernels) or 'none'}",
    ]
    if relu_kernels and not bias_in_library:
        lines.append("Bias and ReLU share a generated kernel after the library convolution.")
    elif relu_kernels:
        lines.append("The library call adds the bias; a generated kernel applies ReLU.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=[case.name for case in CASES], default="reference")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "build")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on the NVIDIA host.")
    disable_tf32()
    case = next(case for case in CASES if case.name == args.case)
    inputs = tuple(t.cuda() for t in random_inputs(case, TIMING_SEED))
    torch.compiler.reset()
    with torch.inference_mode():
        _, sources = run_and_get_code(make_runner(), *inputs)
    code = "\n\n".join(sources)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"inductor_{case.name}.py").write_text(code, encoding="utf-8")
    summary = summarize(code)
    (args.out / f"inductor_{case.name}.txt").write_text(summary, encoding="utf-8")
    sys.stdout.write(summary)


if __name__ == "__main__":
    main()
