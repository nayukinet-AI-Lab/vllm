---
name: v100-add-fallback-op
description: >-
  Register an ATen-native C++ fallback (written against the libtorch stable ABI)
  in csrc/v100_adapter/ for a torch.ops._C custom op that is missing or
  unsupported on NVIDIA V100 (sm_70 / Compute Capability 7.0), bind it via
  STABLE_TORCH_LIBRARY_IMPL, and rebuild for Volta. Use
  this when a model run on V100 crashes with
  "AttributeError: '_OpNamespace' '_C' object has no attribute '<op_name>'" or
  when adding support for a new model architecture on this fork.
targets: ["*"]
---

# Add a V100 (sm_70) fallback for a missing `torch.ops._C` custom op

Follow this procedure whenever a model fails on a V100 (Compute Capability 7.0 / sm_70)
GPU because a C++ custom op does not exist or does not support sm_70. Background and
rationale: `docs/v100_fallback_archtecture/v100_adapter_archtecture.md` and
`docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md`.

**Hard constraint:** never fix this by editing `vllm/model_executor/models/**/*.py` or by
adding `getattr`/`hasattr`/dtype-branching in Python. The fix always lives in
`csrc/v100_adapter/`. See the `v100-csrc-adapter` rule.

## Steps

1. **Identify the missing operator from the stack trace.**
   Look for:
   ```
   AttributeError: '_OpNamespace' '_C' object has no attribute '<op_name>'
   ```
   `<op_name>` is the op to add a fallback for.

2. **Check whether it is already tracked.**
   Open `docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md` and search for
   `<op_name>`. If it is listed as **Supported** on sm_70, the bug is elsewhere (do not
   add a redundant fallback — investigate the real failure instead). If it is **Missing**
   or **Unsupported** and already has a documented strategy, implement that strategy. If
   it is not listed yet, add a new row describing the op, its native target compute
   capability, its sm_70 status (`Missing`), and the fallback implementation you are about
   to write.

   Useful greps:
   ```bash
   grep -rn "STABLE_TORCH_LIBRARY_IMPL(_C" csrc/
   grep -rn "ops.impl(\"<op_name>\"" csrc/
   grep -rn "torch.ops._C.<op_name>" vllm/
   ```
   If the op already has a native CUDA `ops.impl("<op_name>", ...)` in
   `csrc/libtorch_stable/torch_bindings.cpp` (most do), step 4 must also gate that line out.

3. **Implement the ATen-native fallback in C++.**
   Open `csrc/v100_adapter/v100_fallback_ops.cpp` and implement the op with
   `torch::stable::Tensor` (headers `torch/csrc/stable/{library,ops,tensor}.h`). The file is
   compiled into the `_C_stable_libtorch` target (`Py_LIMITED_API` + `TORCH_TARGET_VERSION`),
   so legacy ATen headers (`torch/all.h`, `torch/library.h`) and `at::Tensor` are **not**
   usable (they `#error`). No sm_80+ intrinsics, no Tensor Core PTX. Call ATen primitives that
   already have sm_70-compatible CUDA kernels through, in order of preference:
   1. pre-made wrappers in `torch/csrc/stable/ops.h` (`narrow`, `copy_`, `to`, `full`, ...);
   2. the dispatcher stack (`torch_call_dispatcher("aten::<op>", ...)`, see the `call1`/`call2`
      helpers already in the file) for ops with no `Scalar` argument;
   3. the codegen'd C shim `aoti_torch_cuda_<op>` (`c_shim_cuda.h`) for ops with a `Scalar`
      argument (`Scalar` cannot be boxed through the stable stack).

   Already implemented in the file (use them as templates; fp32 intermediates, cast back to
   the output dtype):
   - `rms_norm` -> `aten::_fused_rms_norm` via the `aoti_torch_cuda__fused_rms_norm` shim
   - `fused_add_rms_norm` -> `residual := input + residual` (`aoti_torch_cuda_add_Tensor`),
     then `rms_norm(residual)` written back in place
   - `silu_and_mul` -> `aten::silu(gate) * up` (`call1` + `aoti_torch_cuda_mul_Tensor`)
   - `silu_and_mul_with_clamp` -> clamp built from `torch::stable::full(...)` +
     `aten::minimum` / `aten::maximum` (there is no clamp shim), `aten::sigmoid`, and the
     Scalar-taking `aoti_torch_cuda_mul_Scalar` / `add_Scalar`
   - `gelu_and_mul` / `gelu_tanh_and_mul` -> `aten::gelu(gate, "none" | "tanh") * up`

   Still planned (not implemented yet; see the matrix): `rotary_embedding` (complex-tensor
   rotation or sin/cos lookup), `get_cuda_view_from_cpu_tensor` (a plain async host-to-device
   copy, not a zero-copy view), `topk_topp_sampler`.

   Match the existing op's signature exactly (same arg types/order, same output
   tensor(s)/in-place semantics) so the Python call site needs no change.

4. **Register the fallback for CUDA dispatch.**
   Add the entry to the existing block at the bottom of the file (inside
   `#ifdef VLLM_V100_ADAPTER`), scoped to the `CUDA` dispatch key:
   ```cpp
   #ifdef VLLM_V100_ADAPTER
   STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
     ops.impl("<op_name>", TORCH_BOX(&v100_adapter::<op_name>));
   }
   #endif  // VLLM_V100_ADAPTER
   ```
   The op's schema (`ops.def`) already lives in `csrc/libtorch_stable/torch_bindings.cpp`;
   do not redefine it. Then gate out the **native** registration of the same op in that
   file, otherwise the dispatcher raises a double-registration error at import time and
   breaks every GPU, not just sm_70:
   ```cpp
   #ifndef VLLM_V100_ADAPTER
     ops.impl("<op_name>", TORCH_BOX(&<op_name>));
   #endif
   ```
   CMake defines `VLLM_V100_ADAPTER` only when every target CUDA architecture is CC < 8.0
   (`VLLM_V100_ADAPTER_ENABLE` in `CMakeLists.txt`), so exactly one CUDA kernel is registered
   per op and Ampere/Hopper/Blackwell builds keep the native kernel. This is a build-time gate;
   never try to choose between the two at dispatch time. Use only the `CUDA` key —
   `AutogradCUDA` is not used anywhere in the stable-ABI sources, so verify it works on the
   stable ABI before relying on it. If the native source itself does not compile for sm_70,
   exclude it through `VLLM_SM70_EXCLUDED_SRCS` / `VLLM_SM70_MOE_EXCLUDED_SRCS` in
   `CMakeLists.txt` and pair that with the same `#ifndef VLLM_V100_ADAPTER` guard.

5. **Rebuild for Volta.**
   ```bash
   TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=4 .venv/bin/python setup.py develop
   ```
   (Run it from the worktree root so that `.venv/bin/python` is that worktree's own
   venv, never the system `python3`. With a single sm_70 arch CMake turns on
   `VLLM_V100_ADAPTER` automatically; with any CC >= 8.0 arch in the list it does not.)
   For iterative work, prefer the incremental build flow in
   `docs/contributing/incremental_build.md` instead of a full rebuild when only
   `csrc/v100_adapter/` changed.

6. **Verify.**
   - Re-run the failing model path and confirm the `AttributeError` is gone and output is
     numerically sane (compare against a CC >= 8.0 run of the same model/prompt if one is
     available).
   - Run/extend the fallback tests in `test_v100/` (`test_fallback_ops.py`; see
     `test_v100/README.md`) — correctness only, per this repo's test policy (kernel perf work
     belongs in `benchmarks/kernels/`). If you add an op whose schema is not yet in
     `test_v100/_c_op_schemas.cpp`, add it there too (used only by the JIT harness).
   - Confirm CC >= 8.0 behavior is unchanged (the adapter registration is compiled out unless
     every target architecture is CC < 8.0, so Ampere/Hopper/Blackwell builds keep the native
     kernel).

7. **Update tracking docs.**
   Update the row for `<op_name>` in
   `docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md` to reflect the final
   fallback strategy actually implemented.
