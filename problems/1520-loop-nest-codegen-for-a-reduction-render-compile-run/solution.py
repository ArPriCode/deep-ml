import ctypes
import os
import subprocess
import tempfile
import numpy as np


def _strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def render_reduce(shape, axes, op="sum", name="reduce"):
    shape = tuple(shape)
    axes_set = set(axes)
    kept_axes = [i for i in range(len(shape)) if i not in axes_set]
    red_axes = list(axes)

    in_strides = _strides(shape)
    out_shape = tuple(shape[i] for i in kept_axes)
    out_strides = _strides(out_shape) if out_shape else []

    in_flat = " + ".join(f"r{i} * {in_strides[i]}" for i in range(len(shape))) if shape else "0"
    out_flat = " + ".join(f"r{axis} * {stride}" for axis, stride in zip(kept_axes, out_strides)) if kept_axes else "0"

    init = "0.0f" if op == "sum" else "-INFINITY"
    update = f"acc = acc + in[{in_flat}];" if op == "sum" else f"acc = fmaxf(acc, in[{in_flat}]);"

    lines = [f"void {name}(float* restrict out, const float* restrict in) {{"]
    indent = 1

    for ax in kept_axes:
        lines.append(f"{'  ' * indent}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{")
        indent += 1

    lines.append(f"{'  ' * indent}float acc = {init};")

    for ax in red_axes:
        lines.append(f"{'  ' * indent}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{")
        indent += 1

    lines.append(f"{'  ' * indent}{update}")

    for _ in red_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    lines.append(f"{'  ' * indent}out[{out_flat}] = acc;")

    for _ in kept_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    lines.append("}")
    return "\n".join(lines)


def run_reduce(shape, axes, x, op="sum"):
    shape = tuple(shape)
    axes_set = set(axes)
    out_shape = tuple(shape[i] for i in range(len(shape)) if i not in axes_set)

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    out_arr = np.empty(out_shape, dtype=np.float32)

    src = "#include <math.h>\n\n" + render_reduce(shape, axes, op=op, name="reduce") + "\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        c_path = os.path.join(tmpdir, "reduce.c")
        so_path = os.path.join(tmpdir, "reduce.so")
        with open(c_path, "w") as f:
            f.write(src)
        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", "-w", c_path, "-o", so_path, "-lm"],
            check=True,
        )
        lib = ctypes.CDLL(so_path)
        fn = lib.reduce
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None
        fn(out_arr.ctypes.data_as(ctypes.c_void_p), x_arr.ctypes.data_as(ctypes.c_void_p))

    return out_arr