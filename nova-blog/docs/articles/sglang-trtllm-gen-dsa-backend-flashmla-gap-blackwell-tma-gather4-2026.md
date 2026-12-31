---
title: "SGLang 把稀疏 attention 交給 TRTLLM-GEN：FlashMLA 在 128K 慢了 60% 的那個洞，是編譯器撞到 Blackwell 新指令的距離"
date: 2026-12-31
tags:
  - compiler
  - gpu-kernel
  - attention
  - sparse-attention
  - tensorrt-llm
  - sglang
  - deepseek
  - blackwell
  - tma
  - interview-material
summary: >
  SGLang PR #41603 把 DeepSeek-V4.1 的稀疏 MLA decode 開了一個 opt-in 後端給 TensorRT-LLM 的
  TRTLLM-GEN kernel。128K context 下 TRTLLM-GEN 跑 44.6–45.1 μs、FlashMLA 73.5–73.8 μs，
  差 60%。這 60% 不是 CUDA C 的技巧，是 Blackwell 上的 TMA LDG.Gather4——
  一條把「非連續 KV page 搬進 SMEM」做成一個硬體原生 bulk gather 的指令。
  OSS 的 FlashMLA 要用 per-thread 多次 global load 模擬，TRTLLM-GEN 直接呼叫新指令。
  這篇把 PR 的接線、kernel 分工、「為什麼 OSS 補不上這個洞」拆開講，
  而且把 SGLang 怎麼在 attention backend layer 做「以廠商 kernel 為主、OSS 為 fallback」的工程細節寫進來。
  這是 compiler job 面試會聽到你講的那種題：**一條新指令讓整個 stack 的分工重寫**。
---

# SGLang 把稀疏 attention 交給 TRTLLM-GEN：FlashMLA 在 128K 慢了 60% 的那個洞，是編譯器撞到 Blackwell 新指令的距離

> 相關 PR：[sgl-project/sglang#41603](https://github.com/sgl-project/sglang/pull/41603)（DSV4.1 opt-in TRT-LLM sparse MLA 後端）
> 相關文件：[TensorRT-LLM Sparse Attention](https://nvidia.github.io/TensorRT-LLM/latest/features/sparse-attention.html)、[TRT-LLM Blog #15 — Optimizing DeepSeek-V3.2 on Blackwell](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs)
> 範圍：Blackwell SM100+（GB200/GB300）、bf16 decode、DeepSeek V3.2 → V4.1 的稀疏 MLA 路徑

---

## 一句話重點

**OSS 推論引擎第一次正式接受「廠商 kernel 比我自己寫的好 60%，而且差距補不回來」這件事。**

SGLang 在 10 月就為 DeepSeek V3.2 寫了一條 NSA/DSA decode 路徑：`FlashMLA`（DeepSeek 自己開源的 MQA kernel）+ `FlashAttention-3 Sparse`（prefill）+ `TileLang`（MLIR-based sparse kernel codegen）。這條路徑在 H100/H200 上是最快的。但只要把硬體換成 Blackwell（SM100 以上，TMA 第五代、第二代 Tensor Core），**NVIDIA 自家的 TRTLLM-GEN kernel 用上了 Blackwell 新引入的 `TMA LDG.Gather4` 指令**——一條「用 TMA 硬體 descriptor 一次 gather 4 個 KV page 進 SMEM」的原生指令。

PR #41603 的 benchmark 很直白：

| backend | decode 時間（128K context, Q/KV prep 除外）| 相對 TRTLLM-GEN |
|---|---|---|
| **TRTLLM-GEN**（NVIDIA 廠商 kernel）| **44.6–45.1 μs** | 1.00× |
| FlashMLA（DeepSeek OSS kernel）| 73.5–73.8 μs | **1.64×（慢 60%）** |

這 60% 不是 microoptimization 差距。這是「編譯器能不能 emit 新指令」的差距。

本篇拆三件事：

1. PR #41603 到底改了 SGLang 的 attention backend 哪一條接線
2. 為什麼 Blackwell 的 `TMA LDG.Gather4` 讓 FlashMLA 的 SMEM pipeline 直接崩掉一節
3. SGLang 用「attention backend 多路分派」處理「OSS kernel 跟不上新硬體」的這個架構決定，對 compiler job 面試代表什麼

---

## 一、PR #41603：它不是加一個 flag，它是在 attention backend layer 做「後端選擇」

先看 SGLang 在 `docs/advanced_features/attention_backend.md` 的 DSA 表格——這張表決定了「什麼硬體、什麼階段、用哪個 kernel」：

```
DSA (DeepSeek Sparse Attention) Backend Matrix
                            Prefill         Decode
Hopper (H100/H200)          FA3Sparse       FlashMLA
Blackwell (GB200/GB300)     FA3Sparse*      trtllm (default, bf16)
Blackwell + DP              FA3Sparse*      trtllm / FlashMLA
```

`trtllm` 這一格是 PR #41603 之前就有、給 V3.2 用的。這個 PR 做的事情是**把 V4.1 也接進去**，而且暴露成一個 CLI flag：

```bash
python -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V4.1 \
    --dsv4-attn-backend trtllm \
    --cuda-graph-backend-prefill disabled \
    --attention-backend fa3
```

三行指令裡藏兩個設計決定：

**`--dsv4-attn-backend trtllm`**：把 decode 從 FlashMLA 切換到 TRTLLM-GEN。這不是單純替換一個 call-site——V4.1 的稀疏 MLA 需要「lightning indexer top-K → sparse MLA decode」兩段 kernel。TRT-LLM 的 kernel bundle 把這兩段都包了，SGLang 等於是把兩個 Python-level operator 替換成一次 C++ 層 kernel launch。

**`--cuda-graph-backend-prefill disabled`**：這一行不是 bug workaround，是**架構邊界**。TRTLLM-GEN 的 decode kernel 走的是 TMA descriptor-based 的動態 KV page gather——而 CUDA Graph 捕獲時這些 descriptor 的生命週期還在爭議中，所以 prefill 階段的 CUDA Graph 得關掉。你看到 `prefill disabled` 不要以為是 ad hoc，它是 Blackwell 上 TMA 硬體 descriptor 跟 CUDA Graph capture 之間一個沒解完的模型問題。

PR 的實作層面，重點是 SGLang 的 attention backend 多態分派。這段大概是這個樣子的擴充：

```python
# sglang/srt/layers/attention/dsa_backend.py (示意)
class DSASparseMLABackend:
    def __init__(self, cfg):
        # 新增 trtllm 分支
        if cfg.dsv4_attn_backend == "trtllm":
            if not _is_blackwell():
                raise RuntimeError("trtllm sparse MLA only on sm_100+")
            self._decode = _TrtllmGenSparseMLA(cfg)
            self._indexer = _TrtllmLightningIndexer(cfg)
        else:
            self._decode = FlashMLAWrapper(cfg)
            self._indexer = SGLangLightningIndexer(cfg)
    ...
```

**為什麼要用這種「後端多路」而不是直接把 TRTLLM-GEN 設成預設**？因為 TRTLLM-GEN 有軟體依賴：**FlashInfer 0.7.0 才過（0.6.18 在 GB300 上一條 dispatch assertion 直接掛）**。SGLang 不能把一個「FlashInfer 版本不到就壞」的路徑設成 default——所以是 opt-in。

這種「廠商 kernel 作為 opt-in、OSS kernel 作為穩定 fallback」的分層，是 2026 下半年 OSS 推論引擎工程化的縮影。vLLM 的 `--linear-backend` flag 是同一種思想（我在 12/01 寫 vLLM #66200 時講過），SGLang 的 `--dsv4-attn-backend` 是這個思想第一次用在 attention path 上。

---

## 二、這 60% 的差距，是一條 Blackwell 新指令

要理解為什麼 TRTLLM-GEN 可以把 128K decode 從 73 μs 壓到 44 μs，得先回到 DSA decode 的物理工作：

> **給定一個 Q token、2048 個 top-K 選出來的 KV 索引（這些索引是分散的、跨 page 的），跑一次 sparse attention**

DeepSeek-V3.2 的規格：top-K=2048、KV cache page size=16、head dim=512 for MLA。這意味著單個 decode step 需要從 HBM 讀 **128 個 page（2048/16）**，而且這 128 個 page 的地址是 scatter 的——不是連續的 2048 個 token。

這就是問題所在。

### FlashMLA 的做法（Hopper-friendly）

FlashMLA 針對 Hopper 寫，SMEM pipeline 長這樣：

```
每個 CUDA block 負責 4 個 heads（4-heads-per-block layout）
每個 block 128 threads = 4 warps

Pipeline per step:
  1. 從 top-K index tensor 讀 N 個 index 到 register
  2. 用 cp.async 多次 global → SMEM 把 N 個分散的 KV page 搬進來
     （每個 page 一次 cp.async，要發 128 次）
  3. 等 cp.async 完成（cp.async_wait_group）
  4. 跑 attention matmul
  5. base-2 softmax
```

這個設計在 Hopper 上已經很好。但**第 2 步「發 128 次 cp.async」在 Blackwell 上變成瓶頸**——Blackwell 的 L2 / SMEM 頻寬升高、Tensor Core 變快，但 cp.async 的 issue rate 沒有線性增長，所以 memory stage 吃不滿 compute stage，整條 pipeline 等 SMEM。

### TRTLLM-GEN 的做法（Blackwell-native）

TRTLLM-GEN 利用 Blackwell 第五代 TMA 的新指令 `TMA LDG.Gather4`。這條指令的語意可以粗略寫成：

```
tma.ldg.gather4 [smem_dst], [tma_descriptor], [indices_vec]
```

**一次指令、硬體原生、搬 4 個 page 的資料進 SMEM**。128 個 page 變成 32 次 TMA 指令，而且每次指令由硬體 copy engine 執行，不佔 warp issue slot。TRT-LLM 的 blog #15 說這一條指令貢獻了 FP8 sparse MLA 最多 47.03% 的 throughput 提升（TPS/GPU）。

OSS 要不要補這個？理論上可以——`cute::copy` + TMA store-with-reduction 的 pattern 已經在 CUTLASS 3.x 有了。但 `LDG.Gather4` 本身**還沒有正式的 inline PTX 包裝**（至少 2026-12 月為止 Triton / TileLang / CUTLASS 都還在加）。這是「編譯器撞到新指令」的典型：**指令存在但 abstraction 層還沒追上**。

這就是 60% 的來源。不是 NVIDIA 工程師比較會寫 CUDA，是 TRT-LLM 可以直接用內部 header `cuda_pipeline_primitives.h`（或類似的 vendor-internal 套路）呼叫 `LDG.Gather4`，OSS 還在等 Triton / CUTLASS 把這個指令抽象化。

**這個差距會被補上。但不是今年。**

---

## 三、這對 compiler job 面試代表什麼

如果你在面 NVIDIA、AMD、Google TPU、SambaNova、Cerebras、或任何做 compiler 的 AI 公司，這個案例是一個「可以講 20 分鐘的題」。拆法：

### (a) 編譯器層

- 「新硬體指令出現，OSS stack 補上的 time-to-abstraction 是多久？」——Hopper 的 `wgmma` 花了 Triton 近一年，`TMA LDG.Gather4` 2026 下半年才有、2027 才會有 OSS wrapper。你是來填這個 gap 的。
- 「為什麼 Triton 不能直接 emit 這條指令？」——因為 Triton 的 TTGIR → PTX lowering 層還沒有這條 intrinsic。要補就是寫 TableGen entry、改 TritonGPU dialect 的 pattern、加 PTX Printer。這是 compiler contributor 一個完整的 PR 大小。
- 「這條指令跟 TMA 其他指令差在哪？」——`cp.async.bulk.tensor` 是連續 region，`LDG.Gather4` 是 scattered page。dialect 上這兩個應該是不同的 op，不是同一個 op 的 variant。

### (b) 系統層

- 「為什麼 SGLang 選 opt-in 而不是 default？」——FlashInfer 0.7.0 依賴、CUDA Graph 衝突、bf16 以外的 dtype 還沒驗。這是 production stability vs peak perf 的經典 tradeoff。
- 「這條路徑怎麼回歸測試？」——TRTLLM-GEN kernel 的 numerics 不一定跟 FlashMLA bit-exact（softmax base、累加 order）。SGLang 的 CI 要有「兩個 backend 的 tolerance-based parity test」，不是 bit-exact。
- 「`--cuda-graph-backend-prefill disabled` 是哪一層的妥協？」——這是暴露給使用者的「架構 escape hatch」。好的系統工程不是不留 escape hatch，是把 escape hatch 的語意講清楚。

### (c) 架構 / 產品層

- 「OSS 推論引擎要不要『接受』廠商 kernel？」——SGLang 這個 PR 的政治意義比技術意義大。它第一次承認：「對新硬體，我們拿 NVIDIA 的 kernel；對舊硬體，我們用自己的。」這個分層會成為下一代 OSS 推論引擎的標準架構。
- 「這對 ML compiler 公司是機會還是威脅？」——兩邊都是。機會是「把這個抽象層做好」（MLIR dialect、Triton frontend、TVM relay 等）。威脅是「如果最後 user 都 fall back 到 vendor kernel，compiler 層的價值在哪」。答案通常是：**在 cross-vendor portability 和 non-standard workload 上**，不在 peak perf 上。

---

## 延伸閱讀與交叉比對

- **SGLang PR #41603**：本文主要來源。注意 PR description 裡 benchmark 的 caveat：「excludes Q/KV preparation」——真實 end-to-end 的差距會小一點，但仍 >40%。
- **TRT-LLM Blog #15（Optimizing DeepSeek-V3.2 on Blackwell）**：NVIDIA 側的正式說明，提到 `TMA LDG.Gather4` 和 47.03% TPS/GPU 提升。
- **TRT-LLM Sparse Attention 文件**：Generation-phase sparse computation 支援 SM 100+，只支援 page-level granularity。這裡解釋了 page granularity 的硬體原因。
- **DeepSeek Sparse Attention from First Principles**（tensoreconomics.com）：kernel 層的 numeric 說明，4-heads-per-block、128 threads、base-2 softmax 來自這一篇。
- **我自己 12/21 的 V4.1-Flash P/D asymmetric 文章**：那篇講 V4.1 架構對編譯器的衝擊，這篇講 V4.1 在 Blackwell 上「用誰的 kernel」。兩篇是姐妹作，可以一起看。

---

## 結語

2026 這一年 attention kernel 的故事，從 FlashAttention-3 → FlashMLA → NSA → DSA → V4.1 稀疏 MLA，每一代都在「算得更少」。**但 2026-12 月這個 PR 的意義不同——它不是算得更少，是第一次 OSS 正式把 decode 的主路交給廠商 kernel**。

如果 2025 是 Triton 把 OSS GPU kernel 的門檻降到「寫 Python 就行」的那一年，2026 可能是 OSS 推論引擎第一次承認「新硬體的第一波 kernel 我追不上，先接 vendor 的、以後再補」的那一年。

對我來說，這篇文章的用途很直接：**面試 compiler 職位時，如果對方問「你最近看了什麼讓你印象深刻的 kernel 工程？」，我會先講這個 PR，然後把 `TMA LDG.Gather4` 跟 Triton TTGIR 的 lowering gap 攤開來講**。這個題目橫跨硬體、編譯器、系統、產品——是 compiler job interview 想聽到你把四層一起講清楚的那種題。

而且差 60% 是硬數字。這種故事不會過時。
