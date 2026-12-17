# sm_70 (V100) vs sm_75+ Custom Ops Compatibility Matrix

This document tracks all C++ custom operators exposed via `torch.ops._C` in vLLM, their minimum hardware requirements, and the C++ Adapter fallback strategy for Compute Capability 7.0 (sm_70).

---

## 1. Custom Ops Matrix & Fallback Strategy

| Custom Op Name (`torch.ops._C.*`) | Native Target Compute Capability | sm_70 Status | Fallback | sm_70 Fallback Implementation (`csrc/v100_adapter/`) |
| :--- | :--- | :--- | :--- | :--- |
| `rms_norm` | sm_80+ | **Missing** | ✅ Implemented | ATen C++ Native: `input * rsqrt(mean(input^2) + eps) * weight` (fp32 intermediate) |
| `fused_add_rms_norm` | sm_80+ | **Missing** | ✅ Implemented | ATen C++ Native: `residual := x + residual`; `input := rms_norm(residual) * weight` (in-place) |
| `silu_and_mul` | sm_80+ | **Missing** | ✅ Implemented | ATen-native on the stable ABI: `aten::silu(gate) * up` |
| `silu_and_mul_with_clamp` | sm_80+ | **Missing** | ✅ Implemented | ATen C++ Native: `(gate.clamp_max(limit) * sigmoid(alpha * gate)) * (up.clamp(±limit) + beta)` |
| `gelu_and_mul` | sm_80+ | **Missing** | ✅ Implemented | ATen-native on the stable ABI: `aten::gelu(gate) * up` |
| `gelu_tanh_and_mul` | sm_80+ | **Missing** | ✅ Implemented | ATen-native on the stable ABI: `aten::gelu(gate, "tanh") * up` |
| `gdn_prefill_conv` | sm_75+ (`tanh.approx.f32` PTX) | **Native, compile fix only** | ⛔ Not dispatched on V100 | Not an adapter op: `csrc/mamba/gdn_prefill_conv.cu` is compiled for sm_70 with `tanh_approx()` falling back to `tanhf()` when `__CUDA_ARCH__ < 750`, only so that the source builds. At runtime the kernel is unreachable on V100: `gdn_prefill_conv_supported()` requires `x.dtype == torch.bfloat16`, and CC < 8.0 always runs FP16 (BF16→FP16 fallback), so GDN prefill uses the existing non-fused path. Verified by building with nvcc 12.6 |
| `rotary_embedding` | sm_80+ | **Missing** | ⏳ Planned | ATen C++ Native: Complex tensor rotation / Sin-Cos lookup |
| `get_cuda_view_from_cpu_tensor` | sm_80+ (UVA) | **Missing** | ⏳ Planned | Standard CUDA Copy: asynchronous host-to-device copy (`non_blocking=true`) (note: copy, not a zero-copy view) |
| `topk_topp_sampler` (FlashInfer) | sm_80+ | **Unsupported** | ⏳ Planned | Native PyTorch Sampler fallback |
| `paged_attention_v1/v2` | sm_70+ | **Supported** | — (native) | Native CUDA Kernel (`sm_70` compiled) — must not be touched |
| `reshape_and_cache` | sm_70+ | **Supported** | — (native) | Native CUDA Kernel (`sm_70` compiled) — must not be touched |
| `silu_and_mul_quant` | sm_90+ (Hopper, FP8) | **Excluded (source doesn't compile)** | ⛔ None needed | Source (`csrc/quantization/activation_kernels.cu`) uses packed BF16/FP8 intrinsics unconditionally; excluded via `VLLM_SM70_EXCLUDED_SRCS`. Only call site (`vllm/model_executor/layers/fusion/fused_act_quant.py`) is gated on `has_device_capability(90)`, so it is never reached on sm_70. |
| `persistent_masked_m_silu_mul_quant` | sm_90+ (Hopper, DeepGEMM) | **Excluded (source doesn't compile)** | ⛔ None needed | Same source/reasoning as `silu_and_mul_quant`; only used by the DeepGEMM-backed batched MoE path, which requires Hopper+. |

> **Implemented fallbacks** live in `csrc/v100_adapter/v100_fallback_ops.cpp`,
> registered via `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` (libtorch stable ABI,
> `torch::stable::Tensor`) under the `#ifdef VLLM_V100_ADAPTER` guard. CMake defines `VLLM_V100_ADAPTER` only for CUDA
> builds whose target architectures are all CC < 8.0; the matching native CUDA
> registrations in `csrc/torch_bindings.cpp` are then gated out
> with `#ifndef VLLM_V100_ADAPTER` so exactly one CUDA kernel is registered per
> op.
>
> The `_C_stable_libtorch` / `_moe_C_stable_libtorch` extension targets (disabled
> during earlier trial-and-error) are re-enabled in both `CMakeLists.txt` and
> `setup.py` (`ext_modules`). A source build for Volta is therefore:
>
> ```bash
> TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=4 .venv/bin/python setup.py develop
> ```
>
> sm_80+-only kernels are kept out of a Volta build automatically: the heavy
> CUTLASS/machete/marlin/fp4/w4a8 families are arch-gated via
> `cuda_archs_loose_intersection`, and the sm_80+ external projects (flash-attn,
> deepgemm, fmha_sm100, flashmla, flashkda, qutlass, tml_fa4) are gated by
> `_HAS_AMPERE_OR_NEWER`. Any unconditionally-listed base source that still fails
> to compile for sm_70 can be excluded via the `VLLM_SM70_EXCLUDED_SRCS` /
> `VLLM_SM70_MOE_EXCLUDED_SRCS` hooks in `CMakeLists.txt` (pair each exclusion
> with an `#ifndef VLLM_V100_ADAPTER` guard on its central registration).
>
> **Path note:** since the 2026-12 upstream merge (`upstream/main` 4e7cb52b59) the former
> `csrc/libtorch_stable/` sources live directly under `csrc/` (e.g. `csrc/torch_bindings.cpp`,
> `csrc/moe/torch_bindings.cpp`, `csrc/quantization/activation_kernels.cu`).

---

## 2. Automated Grep Guidelines for AI Agents

To inspect the codebase for newly added or missing C++ custom ops across vLLM versions:

### 2.1 Find all C++ Op Registrations in `csrc/`
Run the following command to list all operators currently exposed to `torch.ops._C`:
```bash
grep -rn "STABLE_TORCH_LIBRARY_IMPL(_C" csrc/
grep -rn "ops.impl(" csrc/
```

### 2.2 Find all Python-side C++ Op Invocations
Run the following command to find where Python expects `_C` ops:
```bash
grep -rn "torch.ops._C." vllm/
```

### 2.3 Check Available Ops at Runtime in Python
Run this snippet inside your environment to inspect bound operators:
```python
import torch
import vllm._C_stable_libtorch  # the stable-ABI extension that registers torch.ops._C

ops = [attr for attr in dir(torch.ops._C) if not attr.startswith("_")]
print("Currently registered torch.ops._C ops:", ops)
```
