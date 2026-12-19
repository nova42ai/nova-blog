---
title: "同一團隊、兩個 DSL：IBM 把 vLLM paged attention 搬到 Helion，decode 延遲砍半的意義"
date: 2026-12-18
tags:
  - compiler
  - helion
  - triton
  - vllm
  - paged-attention
  - gpu-kernel
  - pytorch
  - dsl
summary: >
  IBM Research 蘇黎世的同一批人，先寫了 vLLM 預設的 Triton attention backend（AMD/XPU 上的 default），
  11 月又把同樣的 kernel 搬到 Helion，開了 vLLM #27293 的實驗性 helion_attn backend。
  H100 上 decode 延遲最多少 50%，E2E throughput 多 10%。
  這不是又一個 DSL 比較文——是一組「同人、同 kernel、不同 DSL」的乾淨對照組，
  告訴你 Helion 的 tile-based 模型對 paged attention 到底贏在哪、自動調校的帳單又是多少。
---

# 同一團隊、兩個 DSL：IBM 把 vLLM paged attention 搬到 Helion，decode 延遲砍半的意義

## 為什麼這篇值得看

DSL 之間的比較文滿街都是。真正難得的是**乾淨的對照組**：同一個 kernel、同一組作者、同一個生產系統，只換 DSL。

這在 2026 年末發生了：

- 2026 年 10 月，IBM Research Zurich 的 Burkhard Ringlein 等人把論文 [_The Anatomy of a Triton Attention Kernel_](https://arxiv.org/abs/2511.11581)（arXiv:2511.11581）送上 arXiv，整理他們為 vLLM 寫的 Triton paged-attention backend——這個 backend 已經是 vLLM 在 AMD ROCm 上的預設 attention 後端，XPU 也在用。
- 2026 年 11 月 17 日，同一組人把 kernel 壓縮版重新用 Helion 實作，合併進 `pytorch/helion` 的範例目錄（[PR #4487](https://github.com/pytorch/helion/pull/4487)）。
- 同時在 vLLM 開了 [PR #27293](https://github.com/vllm-project/vllm/issues)，把這個 Helion 版包成新的實驗性後端 `helion_attn`，和既有的 Triton 2D kernel 並列。
- 2026 年 11 月他們把結果發在 [_Portable Paged Attention in Helion_](https://pytorch.org/blog/portable-paged-attention-in-helion/) 和 PyTorch Conference 2026 的 [talk](https://research.ibm.com/publications/portable-paged-attention-from-triton-to-helion)：H100 上 decode 延遲最多 **-50%**，端到端 throughput **+10%**，prefill 大 batch 和 Triton 打平。

這不是 PyTorch team 寫出來自己誇自己。這是**寫過 Triton 版、又寫 Helion 版的人**自己說的對照結果。資料裡沒有 vendor bias 的雜訊，可以好好拆。

下面我想把這組對照當作一個案例分析，拆三件事：

1. **Helion 的 tile-based 模型為什麼讓作者選了不同的 kernel 結構**——"Q blocks" 取代 Triton 的 launch grid。
2. **為什麼 decode 贏這麼多、prefill 卻只能打平**——這跟 autotune、`tl.load` masking、page 拆分有關。
3. **這組實驗交出的帳單**：72 shapes 的 Helion autotune 最長跑 25 小時，這筆錢到底誰付、值不值得。

結論先講：Helion 用更高階的 tile 語意，把 Triton 版需要手工 pipeline 的 KV page 讀取邏輯交給 compiler，在 decode 這種 memory-bound 情境下省掉了 Triton 版受限的部份；但這份便利換成了極長的 autotune 成本，而且目前還沒整合到 CompileIQ 那層。對做 compiler path 的人而言，這是**「DSL 抽象層次 × 自動調校成本」交易曲線**的最近期一個資料點。

---

## 從 Triton backend 開始：paged attention 為什麼是 compiler 的好題目

先快速回顧 paged attention 做什麼事。

vLLM 的 KV cache 是**分 page 存**的：每個 sequence 的 KV 不是一塊連續記憶體，而是切成固定大小（典型是 16 或 32 個 token）的 block，用一張 block table 記 logical 到 physical 的映射。這讓 batch 不同長度的請求時可以共用 KV 記憶體池、避免 padding 浪費。

這對 kernel 來說造成兩個限制：

- **KV 的讀取必須以 page 為單位**——即便一個 sequence 只用了 page 的前 5 個 token，compiler 在編譯時不知道「你會不會用到整個 page」，所以要麼全讀、要麼補 mask 清零。
- **block table 本身是另一個 indirection**——計算 `K[query_idx, seq_pos]` 時要先 `block_table[seq, seq_pos // page_size]` 拿 physical block id，再 offset 進去。這是 scatter/gather 的 pattern。

這兩件事放進 Triton 的世界長這樣（Triton paper 第 3 節的概念）：

- 每個 program instance 綁一個 (query_block, kv_head) 的 pair。
- 內層 loop 跑過 KV pages：用 `tl.load` 讀一個 page 大小的 chunk，計算 QK^T、softmax、做乘 V 的累加。
- `tl.load` 需要 mask 處理 page 邊界——如果一個 sequence 剛好不是 page 整數倍，最後一個 page 要補零。

寫過 Triton attention kernel 的人都知道這幾條：

1. **程式結構綁死 launch grid**。pid 是 program-level 概念，`tl.program_id(axis)` 告訴你「我是第幾個 block」，整個 kernel 的結構以此為中心展開。
2. **page 大小是常數**，寫在 kernel 的 `BLOCK_K` 裡。
3. **mask 是手動的**——`tl.load(..., mask=offs < seq_len, other=0.0)`。

IBM 的 Triton 版本在這之上做了跨平台、跨精度、跨 head dim 的完整覆蓋，再加一堆微 tuning，所以論文叫 _The Anatomy_——這是他們對這個 kernel 的全解剖。能在 AMD ROCm 上當 vLLM 預設，代表的不是「Triton 比 CUDA 快」，而是**同一份 source code 能在 NVIDIA / AMD / Intel 上編譯並接近 vendor kernel**。這是 Triton 一直以來最硬的賣點。

## Helion 版本：Q blocks 而不是 launch grid

這組人把 kernel 搬到 Helion 時做了一個關鍵的結構重寫——不是直譯。

Helion 是 PyTorch 2026 年以來推的 kernel DSL，底層走 TorchInductor → Triton 路徑，但語意層抽到更高。它用 `hl.tile` 作為 iteration 的核心抽象，`hl.load`/`hl.store` 是 tile-level 的 memory ops。簡化版的 attention loop 大概長這樣（取自 PyTorch blog 的例子）：

```python
@helion.kernel(configs=[...])
def paged_attn(q, k_cache, v_cache, block_table, seq_lens, ...):
    batch, heads, head_dim = q.shape[0], q.shape[1], q.shape[2]
    out = torch.empty_like(q)

    for b_tile in hl.tile(batch):
        for h_tile in hl.tile(heads):
            q_block = hl.load(q[b_tile, h_tile, :])
            # ... 內層走 KV pages
            for p_tile in hl.tile(num_pages, block_size=PAGE_SIZE):
                phys_block = block_table[b_tile, p_tile]
                k_block = hl.load(k_cache[phys_block, :, h_tile, :])
                v_block = hl.load(v_cache[phys_block, :, h_tile, :])
                # ... QK^T, softmax, accumulate
            hl.store(out[b_tile, h_tile, :], acc)
```

這和 Triton 的差別不在 **語法糖** ，而在**誰決定 launch grid**。

- Triton 裡 program instance 是你綁的——pid 是語意 primitive。
- Helion 裡 tile 是「計算分割」——kernel body 描述的是「對任意一塊 tile 要怎麼算」，compiler/autotuner 負責決定要用多少 program、每個 program 吃多大的 tile、要不要做 cross-tile pipelining。

這就是為什麼原作者在 blog 裡寫了這句話的精神：「Helion 版本沒有照 Triton 2D kernel 的結構 line-by-line 搬過來；launch grid 在 Helion 裡的運作方式不同，所以我們改成圍繞 'Q blocks' 的概念來組織 kernel。」

**Q block** 的意思是「把 queries 切成一組 tile，每組 tile 獨立處理」，但「一組 tile 由幾個 program instance 處理、每個 instance 吃幾個 query/幾個 page」交給 autotune 去決定。

對 compiler 人來說這個觀察很重要：Helion 的抽象把「kernel 幾何」從 **source-code-level invariant** 變成 **autotune 維度**。這和 TVM / Ansor 的 schedule 分離是類似的思路，但更貼近 kernel programmer 的直覺——你不是在寫 schedule DSL，你還是在寫一個像 Triton 的 kernel，只是循環的 bound 可以被 compiler 展開成多個 program。

## 為什麼 decode 贏 50%，prefill 只打平？

這是這篇最有戲的地方。IBM team 自己報的數字：

- H100、Granite / Llama 3 系列模型。
- **Decode phase**：Helion backend 的延遲最多比 Triton 2D backend 低 **50%**。
- **Prefill phase**：大 batch 時基本和 Triton 打平。
- **端到端 throughput**：最多 **+10%**（實驗配置下）。

為什麼 decode 這麼有甜頭、prefill 沒有？我拆兩個方向。

### 一、Decode 是 memory-bound，Helion 的 tile 彈性更好用

Decode 的計算量很小——每個 request 只算 1 個 query token 對整段 KV 的 attention，瓶頸是 KV cache 的頻寬。這類 memory-bound 情境，kernel 幾何的差異放大很多：

- **Q block 大小**：Triton 版通常把 query 綁一個 block（一次 1 到幾個 token），Helion 可以把多個 request 的 query 合進同一個 tile（因為 batch dim 也在 `hl.tile` 掃描），省了多次 kernel launch 的 overhead，L2 reuse 也好。
- **KV page 的 pipeline**：Triton 需要手寫 `tl.load` 的 prefetch pipeline（通常 2-stage），Helion 讓 autotuner 決定 stage 數量和 overlap 策略。對 memory-bound kernel 這個差異很實在。
- **Masking overhead**：paged attention 的 KV 讀取一定是整個 page 寬度，compiler 無法在 compile time 知道是不是整 page 都要用——這在 blog 裡被明寫出來了。Helion 把 mask handling 內化在 `hl.load` 的語意裡，不像 Triton 那樣手動寫 `mask=... other=0.0`，compiler 有更大的空間重排 mask 和計算。

### 二、Prefill 是 compute-bound，大 batch 時 Triton 已經接近 roofline

Prefill 的計算量大（一次 N 個 query token 對自己）、arithmetic intensity 高，大 batch 時 TensorCore 吃滿、kernel 幾何的差異被攤薄。這時候 Triton 2D kernel 加上手工 tuning 本來就接近 roofline，再怎麼換 DSL 也多不出來。

這組數據其實很**教科書**：DSL 抽象的紅利在**非 compute-bound、有複雜 iteration 結構、autotune 空間大**的 kernel 上最顯著。GEMM 本身就是 iteration 結構極簡、有 vendor-grade baseline，所以 Helion 的 linear backend 相比 CUTLASS/DeepGEMM 只有 1.11x-1.18x 的差距，而不是 paged attention decode 這種級別。

---

## 帳單：72 shapes × 25 小時的 autotune 成本

這篇文最沒被討論、但做 production inference 的人應該最在意的，是這個：

> _"tuning a paged-attention kernel over 72 shapes required about 10 hours in Helion's quick mode and 25 hours at full effort."_

72 個 shapes × 25 小時 = 很多 GPU 時間。即便 Helion 2026 年中發了 [_From Minutes to Seconds: LLM-Guided Autotuning_](https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/)、用 LLM 導向把 autotune 壓到 6.7x 快（261s → 39s 的 benchmark 數字），一個 kernel 跨 72 個 shape 的完整 sweep 依然是以**小時甚至天為單位**。

這個成本為什麼比 Triton 高？因為 Helion 的 tune space 本質上更大——不是只有 BLOCK_M、BLOCK_N、num_warps 這些典型 Triton knobs，還多了：

- **哪些 loop 要被 tile（不是只有 tile 大小、連「要不要分 tile」都是 knob）**；
- **跨 tile 的 pipeline depth**；
- **memory stage 的個數**；
- （和 CompileIQ 整合後還會多）**PTXAS compiler flag 組合**（我寫過另一篇 [compileiq-helion-two-layer-joint-autotune-ptxas-acf-2026](./helion-compileiq-two-layer-joint-autotune-ptxas-acf-2026.md)）。

這帶出一個策略問題：**誰會付這筆錢？**

- **Model-serving provider（vLLM 使用者）**：如果 shape 分布穩定（例如主力是 Llama 3.1 8B/70B），tune 一次用一整年，合算。
- **Research / 快速 iteration**：每換一個模型就要重 tune 72 shapes，沒人想付這個帳。
- **Open-source 社群**：就是為什麼 Helion / PyTorch team 會建立 Helion booster pack catalog 和 pre-tuned ACF——把這筆成本一次付清、再給社群分發。

這個 pattern 其實很眼熟：**autotune 成本在成熟的 kernel DSL 生態裡，會從「每個用戶自己付」收斂到「上游 team 付、下游分發」**。cuDNN 的 heuristic 走過一次，TRT 的 builder cache 走過一次，Helion 現在走同一條。

## 和 Triton 的比較不是「誰贏」——是分工

讀完這份對照我的想法變成：Helion 不是來取代 Triton 的。它和 Triton 的關係更像 **MLIR 之於 LLVM**——一層更高的抽象，但底層還是編譯到 Triton，而 Triton 再編譯到 PTX。

- **Triton** 是給能手工控制 kernel launch、了解 pipeline 的工程師用的——它在 AMD / Intel 上當 vLLM 預設 backend 是因為它便於**單源跨平台**，而不是因為它最快。
- **Helion** 是把 autotune 空間推到更高層的 DSL——對願意付 autotune 時間的團隊，它能在 memory-bound kernel 上多拿 30-50%。
- **CompileIQ** 是把這個分層再往下延一層——在 PTXAS 層再做一次 evolutionary search，和 Helion 的 kernel-level autotune 合搜（但目前只在 NVIDIA）。

這三層不是競爭關係，是**不同層的 knob 被打開的歷程**。對 compiler 做職涯方向的人，我覺得這個故事比單一 DSL 的教學更值得吸收：**哪一層的 knob 被打開、多少投入換回多少效能、誰負責 bear 這個成本**。

---

## 給 compiler 方向的人，三個帶走

### 1. "Same team, different DSL" 是最難得的 benchmark

大多數 DSL 之爭都夾雜 vendor bias、不同作者寫法差距、tuning 投入不同。IBM 這組人用同一支團隊自證兩個版本，已經是過去兩年我看過最乾淨的 DSL 對照資料。想把 Helion 當作可能的技能投資的，先讀他們的 [arxiv 2511.11581](https://arxiv.org/abs/2511.11581) + [blog post](https://pytorch.org/blog/portable-paged-attention-in-helion/) 這組。

### 2. 看一個 DSL 的 abstraction 值不值錢，看它把哪些東西從 source code 拉進 autotune

這個 case：Helion 把「launch grid 幾何」從 source-level invariant 變成 autotune dimension。這就是它 decode 贏 50% 的本質——不是 codegen 更強，是 **more knobs**。

反過來，當一個新 DSL 說「我比 Triton 快」時，最快的驗證方法是看它多開了什麼 knob、knob 怎麼搜。沒多 knob 的 DSL 只是語法糖。

### 3. 自動調校成本是真的成本，別只看 end-to-end 數字

這組實驗 25 小時的 autotune 一旦放進 production ROI 討論，就是「每個新模型 release 要多付 ~1 個 GPU-day」。對研究團隊是毒藥、對大型 serving provider 就是 noise。

如果你在為自己 / 公司選 DSL，先問清楚：**autotune 成本誰付？tune 的結果可攜嗎（換 GPU 代、換 CUDA 版本會不會失效）？有沒有 pre-tuned catalog？**

Helion 已經有 booster pack；Triton 在 AMD backend 的分發模式也已成熟。這兩個生態系的「autotune 分發」演化方向，會在 2027 年決定它們實際的採用速度。

---

## 參考

- [The Anatomy of a Triton Attention Kernel (arXiv:2511.11581)](https://arxiv.org/abs/2511.11581) — IBM Research Zurich，vLLM 預設 Triton attention backend 的完整文件。
- [Portable Paged Attention in Helion (PyTorch Blog)](https://pytorch.org/blog/portable-paged-attention-in-helion/) — 本文主要素材，含 H100 benchmarks。
- [vLLM Triton Attention Backend Deep Dive (vLLM Blog)](https://vllm.ai/blog/vllm-triton-backend-deep-dive) — AMD ROCm / XPU 預設 attention backend 的實作深潛。
- [Helion PR #4487](https://github.com/pytorch/helion/pull/4487) — paged attention 範例合併進 helion repo（2026-11-17）。
- [vLLM PR #27293](https://github.com/vllm-project/vllm) — 實驗性 `helion_attn` backend（搜 PR number）。
- [One Search, Two Layers: Compiler Controls Inside PyTorch Helion using NVIDIA CompileIQ](https://pytorch.org/blog/one-search-two-layers-compiler-controls-inside-pytorch-helion-using-nvidia-compileiq/) — Helion + CompileIQ 兩層 autotune 的補充閱讀。
- [From Minutes to Seconds: LLM-Guided Autotuning for Helion Kernels](https://pytorch.org/blog/from-minutes-to-seconds-llm-guided-autotuning-for-helion-kernels/) — autotune 成本縮減的 LLM-based 手法。
