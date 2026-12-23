<p align="center">
  <b>Tesla V100（sm_70）向け vLLM — 非公式のコミュニティフォーク</b><br>
  <a href="https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/.github/README.md">English</a> ·
  <a href="https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README.md">本家 vLLM の README</a> ·
  <a href="https://github.com/vllm-project/vllm">本家: vllm-project/vllm</a>
</p>

---

> **ここは vLLM の公式リポジトリではありません。**
> 本家がもう対象にしていない NVIDIA **Tesla V100（Volta、Compute Capability 7.0）** で [vLLM](https://github.com/vllm-project/vllm) を動かし続けるための、非公式のフォークです。
> vLLM プロジェクトとは関係がなく、本家の承認を受けたものでもありません。V100 に関係しないことは、本家を使い、本家を応援してください。
> 本家の README は、手を加えずに [`README.md`](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README.md) に残してあります。

## このフォークがある理由

本家の vLLM は、Ampere（sm_80）以降が前提になりました。新しいカーネルは BF16、FlashAttention、新しい PTX を使い、PyTorch の公式の CUDA 12.8 以降のホイールには、sm_70 がもう入っていません。それでも V100 は、研究室や中古のサーバー、おうちラボの SXM2→PCIe 変換基板の上で、まだたくさん動いています。

このフォークは、そんな V100 を現役で使い続けるためのものです。

- **C++ のアダプター層**（`csrc/v100_adapter/`）: 本家のカーネルが sm_75 / sm_80 以上を必要とする演算に、sm_70 用の代わりの実装を用意します。libtorch の stable ABI でビルドします。
- **ビルド時の切り分け**: sm_70 で通るソースだけをコンパイルします（`VLLM_V100_ADAPTER`、`VLLM_SM70_EXCLUDED_SRCS`）。
- **実行時の代替**: BF16 を頼まれたら FP16 に読み替え、Compute Capability 8.0 未満では FlashAttention と FlashInfer を使いません。
- **本家の定期的な取り込み**: 新しいモデルや機能も、続けて使えるようにしています。

## 現状

| | |
| :-- | :-- |
| ブランチ | `for-v100-fp16-patch`（既定） |
| PyTorch | `2.14.1+cu126`（cu128 以降のホイールは sm_70 を外した） |
| CUDA toolkit | 12.6（torch 2.14 は 12.6 以上が必要、vLLM は 12.8 以上で sm_70 を外す） |
| 精度 | FP16（BF16 は FP16 に読み替え。GPTQ は動く、AWQ は sm_75 が必要） |
| 確認済み | V100-SXM2-16GB の 1 枚と 2 枚（テンソル並列 2） |

## はじめかた

**いちばん手軽なのは Docker です。** [\`docker-v100/\`](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docker-v100/README.jp.md) に、このフォークを sm_70 向けにソースからビルドする multi-stage の Dockerfile（CUDA 12.6 はイメージの中に入っているので、ホストにはドライバーと NVIDIA Container Toolkit があれば大丈夫）と、OpenAI 互換の API として起動する \`compose.yaml\` があります。

```bash
docker build -f docker-v100/Dockerfile.v100 -t vllm-v100:latest .   # リポジトリのルートで
docker compose -f docker-v100/compose.yaml up -d
```

**ホストに直接ビルドする場合:**

1. **ビルド** — toolkit、固定したホイール、`TORCH_CUDA_ARCH_LIST="7.0"` での editable ビルドは [README_v100 §5](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.jp.md) を見てください。
2. **2 枚で動かす** — GPU のつなぎ方によって P2P が固まるときは、`NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` と `--disable-custom-all-reduce` を使います（[README_v100 §7](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.jp.md)）。
3. **何が動くか確かめる** — [sm_70 の演算の対応表](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_fallback_archtecture/sm70_op_compatibility_matrix.md)。

## どのくらい動くか

V100-SXM2-16GB 2 枚での実測: Qwen3-Swallow-8B を FP16、テンソル並列 2、YaRN で 64K の文脈 — 1 本で約 **70 tok/s**、10 本同時で合計 **320 tok/s**。SWE-Bench 風のコーディングベンチでは **pass@1 68 %**（expert の難易度で 82 %）。
詳しくは [V100 2 枚でのコーディングベンチ](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_benchmarks/llmbench_swallow8b.jp.md)。

## ドキュメント

- [README_v100.jp.md](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.jp.md) — アダプター層の実装メモ、ビルド、複数 GPU の設定（[English](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/README_v100.md)）
- [V100 アダプターの設計](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_fallback_archtecture/v100_adapter_archtecture.md)
- [ベンチマーク](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/docs/v100_benchmarks/llmbench_swallow8b.jp.md)

## 貢献

V100 の対応についての issue と pull request は、こちらで歓迎します。対応している GPU でも起きる不具合は、本家の [vllm-project/vllm](https://github.com/vllm-project/vllm/issues) へお願いします。

## ライセンスとクレジット

vLLM は [vLLM プロジェクト](https://github.com/vllm-project/vllm) とその貢献者が開発していて、ライセンスは **Apache License 2.0** です。このフォークも同じライセンスを引き継ぎ（[LICENSE](https://github.com/nayukinet-AI-Lab/vllm/blob/for-v100-fp16-patch/LICENSE)）、V100 向けの変更も同じライセンスで公開しています。
vLLM そのものの功績はすべて本家の作者のみなさんのものです。このフォークは、古い GPU にもう少し活躍してもらおうとしているだけです。
