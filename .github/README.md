<p align="center">
  <b>vLLM for Tesla V100 (sm_70) — an unofficial community fork</b><br>
  <a href="https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/.github/README.jp.md">日本語</a> ·
  <a href="https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README.md">Original vLLM README</a> ·
  <a href="https://github.com/vllm-project/vllm">Upstream: vllm-project/vllm</a>
</p>

---

> **This is not the official vLLM repository.**
> It is an unofficial fork that keeps [vLLM](https://github.com/vllm-project/vllm) running on NVIDIA **Tesla V100 (Volta, compute capability 7.0)** GPUs, which upstream no longer targets.
> It is not affiliated with or endorsed by the vLLM project. For everything that is not V100-specific, please use and support upstream.
> The original upstream README is kept untouched at [`README.md`](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README.md).

## Why this fork exists

Upstream vLLM has moved on to Ampere (sm_80) and newer: recent kernels assume BF16, FlashAttention and newer PTX, and the official CUDA 12.8+ wheels of PyTorch no longer ship sm_70 at all. Yet many V100s are still around — in labs, in second-hand servers, on SXM2-to-PCIe adapter boards in home labs.

This fork keeps them useful:

- **A C++ adapter layer** (`csrc/v100_adapter/`) that provides sm_70 fallbacks for ops whose upstream kernels need sm_75+/sm_80+, built against the libtorch stable ABI.
- **Build-time gating** that compiles only sm_70-compatible sources (`VLLM_V100_ADAPTER`, `VLLM_SM70_EXCLUDED_SRCS`).
- **Runtime fallbacks**: BF16 requests resolve to FP16, FlashAttention / FlashInfer are excluded on compute capability < 8.0.
- **Regular syncs with upstream**, so new models and features keep arriving.

## Status

| | |
| :-- | :-- |
| Branch | `for-v100-fp16-patch` (default) |
| PyTorch | `2.14.1+cu126` (cu128+ wheels dropped sm_70) |
| CUDA toolkit | 12.6 (torch 2.14 needs ≥ 12.6; vLLM drops sm_70 at ≥ 12.8) |
| Dtype | FP16 (BF16 is mapped to FP16; GPTQ works, AWQ needs sm_75) |
| Tested | 1x and 2x V100-SXM2-16GB, tensor parallel 2 |

## Getting started

**The quick way: Docker.** [\`docker-v100/\`](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docker-v100/README.md) has a multi-stage Dockerfile that builds this fork for sm_70 from source (CUDA 12.6 inside the image, only the host driver and the NVIDIA Container Toolkit are needed) and a \`compose.yaml\` that serves it as an OpenAI-compatible API:

```bash
docker build -f docker-v100/Dockerfile.v100 -t vllm-v100:latest .   # from the repository root
docker compose -f docker-v100/compose.yaml up -d
```

**Building on the host instead:**

1. **Build** — see [README_v100 §5](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.md) for the toolkit, the pinned wheels and the `TORCH_CUDA_ARCH_LIST="7.0"` editable build.
2. **Run on two GPUs** — if peer-to-peer hangs on your topology, use `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` and `--disable-custom-all-reduce` ([README_v100 §7](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.md)).
3. **Check what works** — [sm_70 op compatibility matrix](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md).

## What it can do

A real-world run on 2x V100-SXM2-16GB: Qwen3-Swallow-8B in FP16, TP=2, 64K context with YaRN — about **70 tok/s** for one stream and **320 tok/s** in total with 10 concurrent requests, and **68 % pass@1** on an SWE-Bench-style coding benchmark (82 % on its expert tier).
Details: [Coding benchmark on 2x V100](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_benchmarks/llmbench_swallow8b.md).

## Documentation

- [README_v100.md](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.md) — implementation notes for the adapter layer, build and multi-GPU setup ([日本語](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.jp.md))
- [V100 adapter architecture](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_fallback_archtecture/v100_adapter_archtecture.md)
- [Benchmarks](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_benchmarks/llmbench_swallow8b.md)

## Contributing

Issues and pull requests about V100 support are welcome here. Bugs that also happen on supported GPUs belong upstream at [vllm-project/vllm](https://github.com/vllm-project/vllm/issues).

## License and credits

vLLM is developed by the [vLLM project](https://github.com/vllm-project/vllm) and its contributors and is licensed under the **Apache License 2.0**. This fork keeps the same license ([LICENSE](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/LICENSE)); the V100-specific changes are released under it as well.
All credit for vLLM itself goes to the upstream authors — this fork only tries to keep older GPUs in the game.
