# V100 (Compute Capability 7.0) C++ Adapter Architecture Design

## 1. Overview & Purpose
This document outlines the architectural design for supporting modern LLMs (e.g., Qwen2.5/3.5, Gemma-4) on NVIDIA Tesla V100 GPUs (sm_70 / Compute Capability 7.0) within the vLLM execution environment.

Due to the absence of Ampere/Hopper-specific hardware features (e.g., FlashAttention-2/3, FP8/FP4 Tensor Cores, sm_80+ PTX instructions) in sm_70, vLLM's native C++ extensions (`vllm._C`) fail to bind or execute.

To avoid repetitive, brittle Python-level monkey patching (`vllm/model_executor/` and `vllm/kernels/`), this repository adopts an **Invasive-Free C++ Adapter Pattern**. All hardware incompatibilities and missing custom operators are encapsulated within the C++ layer (`csrc/`).

---

## 2. Core Architectural Principles

### 2.1 Open-Closed Principle (OCP)
- **Model Layer (Python):** Python model definition files (e.g., `qwen2.py`, `qwen3_5.py`, `gemma4.py`) must remain **100% upstream compliant**. Do NOT insert `getattr`, `hasattr`, or Python fallback logic inside model definition classes.
- **Dispatch Layer (C++):** All fallback mechanisms for sm_70 must be trapped inside `csrc/` using PyTorch's OpNamespace registration system through the **libtorch stable ABI** (`STABLE_TORCH_LIBRARY_IMPL` / `TORCH_BOX`). The adapter is compiled into the `_C_stable_libtorch` extension (`Py_LIMITED_API` + `TORCH_TARGET_VERSION`), where the legacy ATen API (`at::Tensor`, `TORCH_LIBRARY_IMPL`, `torch/all.h`, `torch/library.h`) is unavailable.

### 2.2 Layer Responsibilities

```
+-------------------------------------------------------------+
| Python Layer (vllm/model_executor/models/)                 |
|  - Qwen2.5 / Qwen3.5 / Gemma-4 Model Definitions            |
|  - Directly calls torch.ops._C.<op_name>(...)                |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| PyTorch Operator Registry (STABLE_TORCH_LIBRARY_IMPL)       |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
| C++ Adapter Layer (csrc/v100_adapter/)                      |
|  - Traps missing sm_80+ custom ops                          |
|  - Dispatches to ATen-native ops via torch::stable::Tensor  |
|    (stable ops.h / dispatcher stack / aoti_torch_cuda_* shim) |
+-------------------------------------------------------------+
```

### 2.3 Build-time gate (`VLLM_V100_ADAPTER`)

The native CUDA kernel for each target op is already registered by
`csrc/libtorch_stable/torch_bindings.cpp`. Registering the adapter's fallback under the same
`_C::<op>` / `CUDA` key would be a double registration and the extension would fail to load on
every GPU. The adapter is therefore selected at **build time**: CMake defines
`VLLM_V100_ADAPTER` only when every target CUDA architecture is CC < 8.0; the adapter's
registrations are wrapped in `#ifdef VLLM_V100_ADAPTER` and the matching native
`ops.impl(...)` lines in `torch_bindings.cpp` in `#ifndef VLLM_V100_ADAPTER`. Exactly one CUDA
kernel per op is registered, and CC >= 8.0 builds are unaffected.

### 2.4 Source layout note

Paths in this document (`csrc/libtorch_stable/...`) are those of the `feature/v100-fp16-patch`
branch. `upstream/main` (4e7cb52b59, 2026-12-17) has folded `csrc/libtorch_stable/` into `csrc/`
(e.g. `csrc/torch_bindings.cpp`, `csrc/moe/torch_bindings.cpp`, `csrc/cuda_vec_utils.cuh`). Update
the paths here, in the matrix and in the rules/skill when `upstream/main` is merged.

---

## 3. Extension & Maintenance Guidelines for AI Agents (Gemini / Claude / Sonnet)

When a new architecture (e.g., Qwen3.5, Gemma-4) introduces unknown C++ custom ops or instructions not supported on sm_70, follow these steps:

1. **Do NOT modify Python model definitions.**
2. **Identify the missing operator:** Check the stack trace for `AttributeError: '_OpNamespace' '_C' object has no attribute '<op_name>'`.
3. **Register the fallback in C++:**
   - Open `csrc/v100_adapter/v100_fallback_ops.cpp`.
   - Implement an ATen-native fallback function on `torch::stable::Tensor` (not `at::Tensor`).
   - Register it under `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` with `ops.impl("<op_name>", TORCH_BOX(&fn))`, inside `#ifdef VLLM_V100_ADAPTER`.
   - Wrap the native `ops.impl("<op_name>", ...)` in `csrc/libtorch_stable/torch_bindings.cpp` with `#ifndef VLLM_V100_ADAPTER` (see 2.3).
   - Only the `CUDA` key is used today; `AutogradCUDA` has not been verified on the stable ABI.
4. **Rebuild the C++ extension:**
   ```bash
   TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=4 .venv/bin/python setup.py develop
   ```
   