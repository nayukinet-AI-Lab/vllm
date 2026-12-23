# V100 2 枚でのコーディングベンチ: Qwen3-Swallow-8B と llmbench（2026-12-23）

[English](llmbench_swallow8b.md)

このフォークを Tesla V100-SXM2-16GB 2 枚で実際に動かした記録です。dense の 8B モデルをテンソル並列で動かし、[llmbench](https://github.com/zephel01/swe-bench)（SWE-Bench 風のローカルベンチ。パッチを当てて隠しテストの pytest を通すかと、コード品質を採点する）で測りました。#10 の upstream の取り込み後の動作確認で、性能を詰めた結果ではありません。

## ハードウェア

| 項目 | 値 |
| :-- | :-- |
| GPU | Tesla V100-SXM2-16GB（sm_70）×2。SXM2→PCIe 変換基板 |
| GPU の接続 | GPU0 は OCuLink（PCIe Gen3 x4）、GPU1 は PCIe x16 スロット。この構成では P2P が動かない（README_v100 §7） |
| 電力の上限 | GPU0 150 W。GPU1 は開始時 200 W、途中で熱の余裕のため 170 W → 150 W に下げた |
| 冷却 | 自作の水冷。280 mm ラジエーター 1 つを 2 枚で共有。負荷中は 2 枚とも 80〜82 ℃で、温度によるクロック制限（`sw_thermal_slowdown`）がかかっていた |
| CPU / メモリ | AMD Ryzen 7 5700X（8 コア）/ 64 GB |
| ドライバー | NVIDIA 580.196.07 |

## ソフトウェア

| 項目 | 値 |
| :-- | :-- |
| vLLM | このフォークの `for-v100-fp16-patch`、`7eea3e6844`（#10 のマージ）、`0.30.1rc1.dev6088` |
| PyTorch | `2.14.1+cu126`、nvcc 12.6、`TORCH_CUDA_ARCH_LIST=7.0` |
| モデル | [`tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2`](https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2)、FP16（量子化なし） |
| ベンチ | llmbench `ea15730`。LAN 上の別の x86 のマシンから、OpenAI 互換 API で実行 |

### 起動コマンド

```bash
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
vllm serve Qwen3-Swallow-8B-RL-v0.2 \
  --served-model-name swallow-8b --dtype float16 \
  --tensor-parallel-size 2 --disable-custom-all-reduce \
  --hf-overrides '{"max_position_embeddings":81920,"rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":40960,"rope_theta":1000000}}' \
  --max-model-len 65536 --gpu-memory-utilization 0.96 --no-enable-extensible-kv-cache \
  --reasoning-parser qwen3
```

オプションの補足:

- **YaRN で 64K に広げる:** モデルの学習時の長さは 40,960 トークン。今の upstream では、YaRN のとき `max_position_embeddings` は「広げたあとの長さ」になっている前提なので、`rope_parameters` と一緒に上書きする必要がある（古い `rope_scaling` の名前は無視される）。約 6 万 2 千トークンの文章に埋めた合言葉を、正しく答えられた。
- **KV キャッシュ:** 64K には 1 枚あたり 4.5 GiB の KV キャッシュが要る。既定の extensible KV cache は、ウォームアップ後の空きを 3.58 GiB と測って起動を止めた。`--no-enable-extensible-kv-cache` と `--gpu-memory-utilization 0.96` で 67,904 トークン（64K の会話 1.04 本ぶん）。メモリーは 1 枚あたり約 16.1 / 16.4 GiB。
- **思考:** ベンチは思考オン（モデルの既定）。`--reasoning-parser qwen3` で、思考は `reasoning_content` に分かれる。思考オフにしたいクライアントは `chat_template_kwargs: {"enable_thinking": false}` を送る。

## ベンチの条件

`llmbench run --lang en --with-l6 --with-l7 --runs 5 --concurrency 5`: 76 問（L1〜L7）× 5 回 = 380 回。`temperature 0.2`、`max_tokens 16384`、タイムアウト 1800 秒。下の参考の実行と、問題・言語・回数をそろえた。

## 結果

| 指標 | Qwen3-Swallow-8B（今回） | 参考: Qwen3.8-Flash-Next IQ3_XXS |
| :-- | --: | --: |
| Resolved 率 | 71.1 % | 93.4 % |
| 平均成功率（pass@1、×5） | 68.2 % | 93.4 % |
| 1 回でも成功した問題 | 84.2 % | — |
| 品質（解けた問題のみ） | 88.5 / 100 | — |
| Combined | 64.2 / 100 | 85.5 / 100 |
| 1 回あたりの平均時間 | 84.7 秒 | 58.5 秒 |
| 1 本あたりのデコード速度 | 44.1 tok/s（5 本同時） | 44.1 tok/s（1 本） |

難易度ごとの成功率（pass@1）:

| 難易度 | 問題数 | Qwen3-Swallow-8B | 参考 |
| :-- | --: | --: | --: |
| L1 easy | 5 | 96 % | 100 % |
| L2 medium | 5 | 80 % | 100 % |
| L3 hard | 10 | 90 % | 98 % |
| L4 expert | 12 | 82 % | 98 % |
| L5 frontier | 8 | 82 % | 100 % |
| L6 architect | 20 | 49 % | 91 % |
| L7 grandmaster | 16 | 49 % | 82 % |

参考は、ずっと大きな MoE モデル（Qwen3.8-Flash-Next、IQ3_XXS の GGUF、思考の予算 4096）を、別のマシンと別の推論エンジン（AMD Strix Halo、vLLM ではない）で動かした結果です。8B の位置づけを見るために並べただけで、エンジン同士の比較ではありません。

### スループット

- 1 本だけ: デコード約 70 tok/s。
- 5 本同時（今回）: 全体で約 185〜230 tok/s、1 本あたり約 44 tok/s。
- 10 本同時（ELYZA-tasks-100 の問題、思考オフ）: 全体で 321.7 tok/s、1 本あたり 32.2 tok/s。100 問が 225 秒（1 本ずつだと 1,053 秒）。
- 長い prefill が弱点: 6 万 2 千トークンの文章の読み込みに 245 秒（約 250 tok/s）。sm_70 には FlashAttention がないので、文脈が長くなるほど attention の計算が重くなる。

### 読み取れること

- FP16 の dense 8B でも、小さな 1 ファイルの修正やレビューの補助なら使える。L4（expert）と L5（frontier）はどちらも 82 %。
- 複数ファイルにまたがる設計や、症状から原因を探る問題（L6/L7）は、約半分に落ちる。
- 380 回のうち 23 回（約 6 %）は、答えが空のまま終わった。`max_tokens` まで考え続けてしまったもので、ほとんどが L6/L7。思考の長さに上限を付ければ、いくらか取り戻せそう。
- 2 枚とも約 3 時間、全力でエラーなく動いた。限界はソフトウェアではなく冷却だった。

## 日本語の品質（ELYZA-tasks-100、参考）

同じサーバーとモデル、思考オフ。採点はローカルの LLM（点数は相対的なもので、ばらつきは約 ±0.06）: **3.71 / 5**（5 点が 46 問）。日本語の答えに中国語や英語の混ざりはなし。比較として、Qwen3-Swallow-32B（Q4_K_M、同じ GPU で llama.cpp）は 3.95。
