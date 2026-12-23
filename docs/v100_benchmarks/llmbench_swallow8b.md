# Coding benchmark on 2x V100: Qwen3-Swallow-8B with llmbench (2026-12-23)

[日本語版](llmbench_swallow8b.jp.md)

This page records a real-world run of this fork on two Tesla V100-SXM2-16GB GPUs: a dense 8B model served with tensor parallelism, measured with [llmbench](https://github.com/zephel01/swe-bench) (an SWE-Bench-style local benchmark: patch → hidden pytest, plus code-quality scoring). It is a functional check of the fork after the upstream sync in #10, not a tuned performance claim.

## Hardware

| Item | Value |
| :-- | :-- |
| GPU | 2x Tesla V100-SXM2-16GB (sm_70) on SXM2-to-PCIe adapters |
| GPU links | GPU0 via OCuLink (PCIe Gen3 x4), GPU1 in a PCIe x16 slot. P2P does not work in this topology (see README_v100 §7) |
| Power limit | GPU0 150 W; GPU1 200 W at start, lowered to 170 W and then 150 W during the run (thermal headroom) |
| Cooling | Custom water loop with one 280 mm radiator shared by both GPUs. Both GPUs sat at 80-82 °C under load and were thermally throttled (`sw_thermal_slowdown`) |
| CPU / RAM | AMD Ryzen 7 5700X (8 cores) / 64 GB |
| Driver | NVIDIA 580.196.07 |

## Software

| Item | Value |
| :-- | :-- |
| vLLM | this fork, `for-v100-fp16-patch` at `7eea3e6844` (merge of #10), `0.30.1rc1.dev6088` |
| PyTorch | `2.14.1+cu126`, nvcc 12.6, `TORCH_CUDA_ARCH_LIST=7.0` |
| Model | [`tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2), FP16 (no quantization) |
| Benchmark | llmbench `ea15730`, run from a separate x86 client over the LAN (OpenAI-compatible API) |

### Server command

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
vllm serve Qwen3-Swallow-8B-RL-v0.2 \
  --served-model-name swallow-8b --dtype float16 \
  --tensor-parallel-size 2 --disable-custom-all-reduce \
  --hf-overrides '{"max_position_embeddings":81920,"rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960,"rope_theta":1000000}}' \
  --max-model-len 65536 --gpu-memory-utilization 0.96 --no-enable-extensible-kv-cache \
  --reasoning-parser qwen3
```

Notes on the flags:

- **YaRN to 64K.** The model is trained at 40,960 tokens. With current upstream, YaRN expects `max_position_embeddings` to already be the *scaled* length, so it has to be overridden together with `rope_parameters` (the old `rope_scaling` key is ignored). A 62K-token needle-in-a-haystack prompt was answered correctly.
- **KV cache.** 64K tokens need 4.5 GiB of KV cache per GPU. The (default) extensible KV cache measured only 3.58 GiB after warmup and refused to start; `--no-enable-extensible-kv-cache` with `--gpu-memory-utilization 0.96` gives 67,904 tokens (1.04x of one 64K request). Memory use is ~16.1 of 16.4 GiB per GPU.
- **Thinking.** The benchmark ran with thinking on (the model default); `--reasoning-parser qwen3` moves the thought into `reasoning_content`. Clients that want thinking off send `chat_template_kwargs: {"enable_thinking": false}`.

## Benchmark settings

`llmbench run --lang en --with-l6 --with-l7 --runs 5 --concurrency 5`: 76 tasks (L1-L7) x 5 attempts = 380 attempts, `temperature 0.2`, `max_tokens 16384`, timeout 1800 s. Same task set, language and repetition count as the reference run below.

## Results

| Metric | Qwen3-Swallow-8B (this run) | Reference: Qwen3.8-Flash-Next IQ3_XXS |
| :-- | --: | --: |
| Resolved rate | 71.1 % | 93.4 % |
| Mean success rate (pass@1, x5) | 68.2 % | 93.4 % |
| Tasks solved at least once | 84.2 % | — |
| Quality (resolved only) | 88.5 / 100 | — |
| Combined | 64.2 / 100 | 85.5 / 100 |
| Mean latency per attempt | 84.7 s | 58.5 s |
| Decode speed per stream | 44.1 tok/s (5 concurrent) | 44.1 tok/s (1 stream) |

Success rate (pass@1) by tier:

| Tier | Tasks | Qwen3-Swallow-8B | Reference |
| :-- | --: | --: | --: |
| L1 easy | 5 | 96 % | 100 % |
| L2 medium | 5 | 80 % | 100 % |
| L3 hard | 10 | 90 % | 98 % |
| L4 expert | 12 | 82 % | 98 % |
| L5 frontier | 8 | 82 % | 100 % |
| L6 architect | 20 | 49 % | 91 % |
| L7 grandmaster | 16 | 49 % | 82 % |

The reference is a much larger MoE model (Qwen3.8-Flash-Next, IQ3_XXS GGUF, thinking budget 4096) on a different machine and inference engine (AMD Strix Halo, not vLLM). It is shown only to place the 8B result; the two runs are not a like-for-like engine comparison.

### Throughput

- Single stream: ~70 tok/s decode.
- 5 concurrent attempts (this run): ~185-230 tok/s total, ~44 tok/s per stream.
- 10 concurrent requests (ELYZA-tasks-100 prompts, thinking off): 321.7 tok/s total, 32.2 tok/s per stream; 100 prompts in 225 s versus 1,053 s sequentially.
- Long prefill is the weak spot: a 62K-token prompt took 245 s (~250 tok/s). sm_70 has no FlashAttention, so attention cost grows quickly with context length.

### Observations

- An 8B dense model at FP16 is usable for small, single-file fixes and review assistance: L4 (expert) and L5 (frontier) both pass at 82 %.
- Multi-file design and symptom-driven diagnosis (L6/L7) drop to about half.
- 23 of 380 attempts (~6 %) ended with an empty answer: the model kept thinking until `max_tokens`. Most were L6/L7 tasks. A thinking budget would likely recover some of these.
- Both GPUs ran for ~3 hours at full load without errors; the limiting factor was cooling, not the software.

## Japanese quality (ELYZA-tasks-100, for reference)

Same server and model, thinking off, judged by a local LLM (scores are relative, about ±0.06 run-to-run): **3.71 / 5** (46 answers scored 5). No Chinese or English mixed into Japanese answers. For comparison, Qwen3-Swallow-32B (Q4_K_M, llama.cpp on the same GPUs) scored 3.95.
