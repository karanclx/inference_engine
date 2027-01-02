"""Offline CUDA compilation smoke test with Triton 3.5.1 on Linux."""

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as compile_kernel

from inference_engine.triton_attention import candidates
from inference_engine.triton_kernels import decode_pages, merge_pages


def build(target, fn, types, values, warps=4):
    signature = dict(zip(fn.arg_names, types + ["constexpr"] * len(values), strict=True))
    constants = dict(zip(fn.arg_names[len(types):], values, strict=True))
    source = ASTSource(fn=fn, signature=signature, constexprs=constants)
    kernel = compile_kernel(source, target=target, options={"num_warps": warps})
    binary = kernel.asm["cubin"]
    if not binary:
        raise RuntimeError("missing CUDA binary")
    print(f"sm{target.arch} {fn.__name__} D={constants['DIM']} splits={constants['SPLITS']} "
          f"tile={constants.get('TILE')} warps={warps} {len(binary)} bytes")


def main():
    for arch in (80, 90):
        target = GPUTarget("cuda", arch, 32)
        for dim, splits, quant in ((32, 1, False), (64, 1, True), (128, 4, False), (256, 8, True)):
            cache = "*i8" if quant else "*fp16"
            pointers = ["*fp16", cache, "*fp32", "*i32", "*fp16", "*fp32"]
            launches = list(candidates(splits, dim))
            for launch in launches:
                build(target, decode_pages, pointers + ["i32"] * 4,
                      [8, 2, dim, 16, launch.splits, launch.tile, quant, dim ** -0.5], launch.warps)
            for parts in sorted({launch.splits for launch in launches} - {1}):
                build(target, merge_pages, ["*fp32", "*fp16"], [dim, parts])


if __name__ == "__main__":
    main()
