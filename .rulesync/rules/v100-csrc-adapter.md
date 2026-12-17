---
root: false
targets: ["*"]
description: "V100 (sm_70) C++ Adapter Pattern: keep Python model code upstream-compliant and trap missing torch.ops._C custom ops in csrc/v100_adapter/ via STABLE_TORCH_LIBRARY_IMPL (libtorch stable ABI)"
globs: ["vllm/model_executor/models/**/*.py", "csrc/v100_adapter/**/*", "docs/v100_fallback_archtecture/**/*"]
---

# V100 (Compute Capability 7.0) C++ Adapter Pattern

Source of truth: `docs/v100_fallback_archtecture/v100_adapter_archtecture.md` and
`docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md`. Read both before
touching model code or `csrc/v100_adapter/`.

## 1. Python model layer stays 100% upstream-compliant

- `vllm/model_executor/models/**/*.py` (e.g. `qwen2.py`, `qwen3_5.py`, `gemma4.py`) must
  remain byte-for-byte mergeable with upstream `vllm-project/vllm`.
- Never insert `getattr`, `hasattr`, `try/except AttributeError`, dtype branching, or any
  other sm_70-conditional logic inside a model definition file or a layer under
  `vllm/model_executor/`.
- **Known exception:** `ApplyRotaryEmb.forward_cuda`
  (`vllm/model_executor/layers/rotary_embedding/common.py`) falls back to `forward_native`
  when `vllm.vllm_flash_attn.layers.rotary` cannot be imported. It depends on a build
  artifact (the vllm-flash-attn external project, which is not built for sm_70), not on the
  compute capability or dtype, and the import is resolved once via `functools.cache`. Do not
  copy this pattern for other layers; any new exception must be recorded here.
- If a model calls `torch.ops._C.<op_name>(...)` and that op is missing or misbehaves on
  sm_70, the fix belongs in the C++ adapter layer (section 2 below), never in the Python
  call site.
- This rule is independent of, and in addition to, the existing CC < 8.0 dtype/attention
  fallback gating (BF16->FP16 in `_get_and_verify_dtype()` in `vllm/config/model.py`;
  FLASH_ATTN/FLASHINFER exclusion in `vllm/platforms/cuda.py`).
  Those gates may live in platform/attention-selection code; they must not spread into
  model definition files.

## 2. All sm_70 custom-op gaps are trapped in the C++ adapter

- Missing or incompatible `torch.ops._C.*` ops on sm_70 are registered as fallbacks in
  `csrc/v100_adapter/v100_fallback_ops.cpp` using ATen-native operations expressed on the
  **libtorch stable ABI** (`torch::stable::Tensor`, `torch/csrc/stable/*`). The file is
  compiled into the `_C_stable_libtorch` target (`Py_LIMITED_API` + `TORCH_TARGET_VERSION`),
  so legacy ATen headers (`torch/all.h`, `torch/library.h`, `at::Tensor`) must **not** be
  used there — they `#error` out under `TORCH_TARGET_VERSION`.
- Fallbacks are bound via `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` with
  `ops.impl("<op>", TORCH_BOX(&fn))`, wrapped in `#ifdef VLLM_V100_ADAPTER`. The
  `_C` library is the one declared by `STABLE_TORCH_LIBRARY` in
  `csrc/torch_bindings.cpp`, which already registers a native CUDA kernel
  for most of these ops. To avoid a double-registration error, **every** adapter
  registration needs the matching native `ops.impl(...)` in that file wrapped in
  `#ifndef VLLM_V100_ADAPTER`; CMake defines the macro only when all target CUDA
  architectures are CC < 8.0, so exactly one CUDA kernel is registered per op and CC >= 8.0
  builds are unaffected. Only the `CUDA` dispatch key is used by the adapter; do not assume
  `AutogradCUDA` works on the stable ABI without verifying it first.
- The Python call site (`torch.ops._C.<op_name>`) is unchanged — the dispatcher silently
  routes sm_70 to the adapter implementation.
- Layout note: since the 2026-12 upstream merge (`upstream/main` 4e7cb52b59) the stable-ABI
  sources live directly under `csrc/` (e.g. `csrc/torch_bindings.cpp`,
  `csrc/moe/torch_bindings.cpp`); the former `csrc/libtorch_stable/` directory no longer exists.
- Consult `docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md` for the
  current status and fallback strategy of each op (e.g. `rms_norm`, `rotary_embedding`,
  `silu_and_mul`, `gelu_and_mul` are **Missing** on sm_70 and need an ATen fallback;
  `paged_attention_v1/v2` and `reshape_and_cache` are natively **Supported** on sm_70 and
  must not be touched). Update that matrix when a fallback's status changes.
- When a new architecture introduces an unknown op failure
  (`AttributeError: '_OpNamespace' '_C' object has no attribute '<op_name>'`), add the
  fallback in `csrc/v100_adapter/v100_fallback_ops.cpp` rather than working around it in
  Python. See the `v100-add-fallback-op` skill for the exact procedure.

## 3. Rebuilding after a `csrc/v100_adapter/` change

Full rebuilds are wasteful for adapter-only changes; follow
`docs/contributing/incremental_build.md` and target Volta explicitly:

```bash
TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=4 .venv/bin/python setup.py develop
```

## 4. Review checklist

Before approving any diff touching V100 compatibility:

- [ ] No `getattr`/`hasattr`/dtype-branching added to `vllm/model_executor/models/**`.
- [ ] Any new sm_70 fallback lives in `csrc/v100_adapter/v100_fallback_ops.cpp` and is
      registered through `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` inside
      `#ifdef VLLM_V100_ADAPTER`, with the matching native `ops.impl(...)` in
      `csrc/torch_bindings.cpp` wrapped in `#ifndef VLLM_V100_ADAPTER`.
- [ ] No legacy ATen API (`at::Tensor`, `torch/all.h`, `torch/library.h`,
      `TORCH_LIBRARY_IMPL`) was introduced in `csrc/v100_adapter/`.
- [ ] `docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md` is updated if an
      op's status or fallback strategy changed.
- [ ] CC >= 8.0 (Ampere/Hopper/Blackwell) behavior is unaffected (adapter dispatch is
      scoped to CUDA ops that are only missing on sm_70; it must not shadow the native
      sm_80+ kernels).
