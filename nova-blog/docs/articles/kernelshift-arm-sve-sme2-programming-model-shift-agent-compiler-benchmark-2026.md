---
title: "KernelShift — When the Problem Isn't the Instruction, It's the Programming Model"
date: 2026-12-07
tags: [compiler, arm, sve, sme2, kernel-benchmark, llama-cpp, agent, cmu]
summary: "CMU 的 KernelShift 把『演進中的 CPU 硬體』做成 benchmark：99 個 kernel、1.6K workloads、Neon/SVE/SVE2/SME2 四個世代。agents 打爆 -O3 2.4–19.8×，但遇到 SME2 的 ZA 矩陣 tile——不是新指令，而是新 programming model——整排崩盤。這篇講這份 benchmark 為什麼對 compiler 工程師比對 agent 工程師更有價值。"
---

# KernelShift — When the Problem Isn't the Instruction, It's the Programming Model

> "Agents pick up new instructions well. When the programming model changes, they fall behind."
> — KernelShift project page, CMU L3

11 月 22 日 CMU L3（Sean Welleck 組）和 Arm 合作放出 KernelShift（arXiv 2611.29590）。表面上它是又一個 agent benchmark，和 Dec 4 我寫過的 KernelBench-correctness-illusion 是同個家族。但 KernelShift 真正值得談的地方不在「哪個 agent 分數高」，而在它把一件事變成可量化的 benchmark：**ISA 擴充的真正難點從不是新指令本身，而是 programming model 的斷層**。

對一個正在朝 compiler 方向布局的人來說，這份 benchmark 其實是一面鏡子：auto-vectorizer 走到哪、DSL lowering 該在哪裡接管、agent 加 compiler 的分工點該畫在哪，KernelShift 的數字都給了很清楚的答案。

---

## 一、benchmark 設計：把「演進中的硬體」做成真實題目

KernelShift 把硬體演進定義成一個序列：h1 → h2 → … → hT，kernel 目標不變，但「快」的寫法會整組翻掉。Arm 這條線剛好是最乾淨的範本：

| 世代 | 核心模型 | 代表硬體 |
| --- | --- | --- |
| Neon | 128-bit 固定寬度 SIMD | 任何 64-bit Arm CPU |
| SVE | vector-length agnostic（VLA） | AWS Graviton3 (c7g) |
| SVE2 | VLA + 整數擴充 | AWS Graviton4 (c8g) |
| SME2 | **2D matrix tile（ZA storage + streaming mode）** | Apple M4 |

Neon → SVE 是「寬度可變」，本質上還是 lane-major 的 SIMD；SME2 不同——它引入 ZA tile、streaming SVE mode、MOPA（outer product accumulate）等指令，是**一個新的 2D 計算模型**，不是「加幾個新指令讓 compiler 自動對映」就能解決的東西。

這件事其實 Arm 自己早就講過：KleidiAI 裡的 SME2 kernel 是純手工的，SVE 版本不能直接搬過來用。KernelShift 的貢獻，是把這個「斷層」變成數字。

### 題目來源

Kernel 規格數 99 個，來自四個真實 open-source 專案：

- **ncnn** — 23 個（視覺 model 的推論核心）
- **llama.cpp** — 26 個（LLM 推論 fast path）
- **Arm SIMD Loops** — 24 個（經典 loop 範例）
- **KleidiAI** — 26 個（6 個 SVE + 20 個 SME2，Arm 官方優化庫）

每個 kernel 配上約 1,582 個隱藏 workload（paper 說 ~1.6K）。ncnn 的 shape 來自 vision model trace，llama.cpp 的 shape 來自 ShareGPT prompt 的實際 token 分布——這點很重要，不是合成的 benchmark shape。

> **一個數字歧異的提醒**：paper 的 abstract 和 intro 都是 99 個 kernel，但 project page 寫「144 real optimization tasks」和「144 kernels · 99 in the evaluation set」。可能的解讀是 dataset 釋出 144 題但 evaluation set 只用 99 個（另外 18 個 GEMM 用於 end-to-end，剩 27 個來源不明）。等 PDF 補完可以釐清，暫時以 99 為準。

### 「task」長什麼樣

- **輸入**：portable C++ scalar implementation（能跑但慢）、function signature、symbolic shape 與 dtype
- **允許的動作**：可以重寫整個 kernel、任意用目標 ISA 的 intrinsics / inline asm
- **評分**：geometric mean of `expert_time / agent_time` across all workloads；對不上 correctness 就是 0 分
- **correctness**：每個 workload 有 per-kernel tolerance，量化 kernel 用 SQNR
- **主指標**：Speedup@40——40 個 tool call 內最好的通過版本
- **硬限制**：multi-thread 的解一律拒收（避免用平行化掩蓋 ISA 問題）
- **執行環境**：pinned single core、isolated process、wall-clock timing

這套設計把 agent 放到了和 compiler 最接近的工作姿勢：**single-thread、single-core、同一個 ABI**。沒有平行化可以藏。

---

## 二、六種 harness × 七個 model × 40 call budget

KernelShift 比的不是「最強的 agent」，比的是「agent 系統在 ISA 演進下的 degradation pattern」。所以它掃了很廣：

- **Harness**：Claude Code、Codex、nanobot、minimal tool-call loop，加一個 single-shot no-tools baseline
- **Model**：Claude Opus 4.8、Claude Sonnet 4.6、GPT-5.6-sol、GPT-5.6-luna、DeepSeek-V4-Pro、GLM-5.3（end-to-end 另加 Claude Fable 5.1）
- **Budget**：40 個 tool call 內（compile / evaluate / disassemble 都算）；test-time scaling 的 ablation 開到 100
- **Baseline**：原始 `-O3` 的 SVE-enabled build、auto-vectorized compiler 版本、library 本身的手寫 kernel

這組設計抓到一件事：agent harness 在 SVE 和 SME2 的排名是不一樣的，表示這不只是 model 問題，是 **harness × ISA 互動**。

---

## 三、第一組數字：agents 整碗端走 compiler

Table 2，SVE（Graviton3）、geomean Speedup@40 vs. **library code**：

| Source | Best harness × model | Speedup@40 |
| --- | --- | --- |
| ncnn | nanobot + GLM-5.3 | **2.743×** |
| llama.cpp | nanobot + GLM-5.3 | **1.954×** |
| Arm SIMD Loops | Claude Code + Opus 4.8 | **1.555×** |
| KleidiAI (SVE 子集) | Claude Code + Opus 4.8 | **0.701×** |

同一張表 vs. **auto-vectorized `-O3`** baseline：每一個 source、每一個 system 都贏，區間 2.4–19.8×。`-O3` 自己最多只有 expert kernel 的 0.47×。

幾個觀察：

1. **ncnn 和 llama.cpp 被 agent 完全壓著打**。這兩個 library 的 SVE 支援是社群補丁式演進，不是從頭為 SVE 設計的。agent 在裡面找到的是 expert 沒來得及吃的紅利。
2. **KleidiAI 還是贏不過**。Arm 官方庫代表當前 SVE 手工優化的天花板，agent 平均只拿到 70%。
3. **Compiler auto-vectorizer 的位置變得尷尬**。相對 library code 它只有 0.47×；相對 agent 它落後 2.4–19.8×。對 compiler 工程師來說，這個差距不是「autovec 不夠努力」，而是**autovec 在 register pressure、unrolling 選擇、prefetch 策略上缺的是上下文**——而這正是 agent + disassembly feedback 在做的事。

### 翻譯到 compiler 工程師的語言

這張表在說：**今天 auto-vectorizer 和 expert kernel 的落差大約是 2×，agent 系統在中間能補上 1.5×–2.7× 的大部分，剩下 1× 的 gap 是 ISA-aware micro-arch 細節**。對 LLVM/MLIR 圈，這個 gap 是 TileSelection / 排程 / register banking 的設計題，不是 IR 下降的設計題。

---

## 四、關鍵戲：SVE → SME2 的 programming model 斷層

這才是論文真正想講的東西。看一個數字：

> **KleidiAI SVE → SME2，mean of 3 runs，GLM-5.3 從 0.46× 掉到 0.21×。**
> 五個 model 裡有三個掉到一半以下。Claude Opus 和 Sonnet 是唯二沒掉的。

然後看 SME2 的 ZA tile 使用率。SME2 的核心 primitive 是 MOPA（outer product accumulate）+ ZA register storage，不用這個就沒有 SME2 的速度：

| Model | 18 題中「最終解有用 ZA tile」的題數 |
| --- | --- |
| Claude Opus 4.8 | 15/18 |
| Claude Sonnet 4.6 | 5/18 |
| GLM-5.3 | 5/18 |
| DeepSeek-V4-Pro | 1/18 |

數字差距大到不像同一個 benchmark。case study `gemm_bf16_n512_k512`：Opus 4.8 用 MOPA/ZA tile 達 0.94× expert；Sonnet 4.6 只有 0.06×；DeepSeek-V4-Pro 0.05×。

### Compile failure 跟著 ISA surface 線性升高

同一個 seed 下：

- Neon tier：**13%** compile 失敗率
- streaming SVE tier：**20%**
- 完整 SME2 tier：**24%**

這句話翻一下就是：**agent 其實「知道」SME2 的指令存在，但不知道怎麼讓 streaming mode + ZA storage + MOPA + inner loop shape 四件事同時合法**。這和 LLVM backend 處理 SME 時遇到的問題幾乎一模一樣——legalization 條件不是指令級的，是「ZA 必須先 enable、tile 必須先 zero、streaming mode 進出有 register spill 約束」這種跨指令狀態。

官方 quote（兩句都在 project page 上）：

> "current agents do not yet reliably adapt to new extensions that require unfamiliar programming models, such as SME2's matrix tiles."

> "Agents pick up new instructions well. When the programming model changes, they fall behind."

---

## 五、End-to-end：llama.cpp 跑 Graviton4

Benchmark 做到這一步其實還只是 micro-benchmark。KernelShift 做了一個很誠實的 end-to-end：把 agent 寫出來的 matmul 補回 llama.cpp fast path，在 Graviton4 上跑：

- **Prefill 1.3–1.6×** 快於 llama.cpp 現行 SVE path
- **Token generation 1.04–1.1×**

Token gen 提升小，prefill 提升明顯——這完全符合 compute-bound vs memory-bound 的直覺。Prefill 是 GEMM-bound，agent 的 SVE kernel 直接換進去就有效果；decode 是 memory-bound，kernel 寫得多好幫助有限。

對 inference infra 的人來說這個數字其實是「agent-generated kernel 已經可以進 production llama.cpp fast path」的第一個 benchmarked evidence（受限於 single-core、non-threaded 的 KernelShift 設定）。

---

## 六、對 compiler 工程師的四個 takeaway

### 1. Auto-vectorizer 的 ceiling 遠低於你以為的

Agent 加上 feedback loop 能從 compiler auto-vec 之上再榨 2.4–19.8×。這個 gap 不是「compiler 不夠聰明」，是 **compiler 不看 workload 分布、不做 workload-aware 的 tile shape 選擇**。這個 observation 是 polyhedral autotuning、DSL (Triton/TVM) 存在的核心理由，KernelShift 第一次在 ARM CPU 上把這件事量化。

### 2. ISA 新增 ≠ programming model 新增

Neon → SVE 是「寬度可變」，compiler backend 加 lowering pattern 就能大致吃到。SME2 是另一種東西：ZA tile 的狀態、streaming mode 的進出、MOPA 的 accumulator 寫回——這不是指令 ISel 的題目，是**整段 region 的 state machine**。LLVM 的 AArch64 SME lowering 走的路（mode transition 要在 outlined region 外、ZA 必須 attribute 標記）本質上和 agent 系統的失敗模式對應到的是同一個困難。

### 3. KernelBench 和 KernelShift 畫出兩條不同的軸

- **KernelBench**（GPU，Stanford）：單一 target、agent 在固定硬體上優化
- **KernelShift**（CPU，CMU + Arm）：固定 kernel、硬體 along evolution

後者才是「新 chip 剛上市、compiler team 要決定投多少工去補」的 benchmark。這條軸對 autonomous driving / embedded 的人特別重要，因為那邊硬體演進比資料中心快、支援預算又小。

### 4. 「agent + compiler + disassembler」是一個新的 toolchain 原語

KernelShift 有個設計細節值得注意：budget 把 compile + evaluate + **disassemble** 都算進 40 call。這暗示 agent 在這類任務裡會回去讀 assembly。這把 compiler 工程師熟悉的 inspection loop 搬進了自動化系統——意思是**未來的「compiler team」裡 agent 不是取代工程師，而是取代那個「反覆改 pragma / intrinsics / 讀 objdump」的 inner loop**。

---

## 七、沒被問的問題

論文誠實，但也留下幾個我想繼續追的方向：

1. **18 個 KleidiAI SME2 題的 ZA-tile 使用率只有 Opus 15/18 達標**——剩下的 3 題是什麼題型？如果是 non-GEMM（conv、attention 之類）那又是一道新的門檻。
2. **harness × ISA 的 interaction**。為什麼 nanobot + GLM-5.3 在 SVE 稱霸、Claude Code + Opus 4.8 在 SME2 稱霸？兩個 harness 的 tool（compile 錯誤回饋格式、disassembly 選項）差在哪？
3. **Spec 和 evaluation 的 144 vs 99 到底怎麼分**。這會影響別人復現 end-to-end 時能對照哪一組數字。
4. **跟 LLVM 本身的交互**。KernelShift 的 `-O3` baseline 是哪一版 LLVM？新版 AArch64 SME lowering 進來後 autovec 會不會縮小和 agent 的 gap？

這幾題 benchmark 都沒答，但 benchmark 的價值就在它讓這些題變得可以答。

---

## 八、Compiler 職涯角度的小結

這篇 benchmark 對我的 compiler-path 有兩個直接意義：

1. **ARM 側的 lowering 工作沒有退潮**——SME/SME2 的 MLIR dialect、LLVM backend、autovec 擴充都是接下來 1–2 年會出大量 open-source PR 的地方（參考 Dec 5 我寫的 MLIR nano-kernels CPU 文章）。LLVM AArch64 的 SME 支援目前還在補完，加上 Arm 自己開源 KleidiAI 和 SIMD Loops，這條線很適合當 OSS 練習場。
2. **「agent 輔助 compiler engineer」已經不是推測**。KernelShift 的 Speedup@40 數字證明 agent loop 可以追上 expert 的 70–90%。下一步就是這類 loop 被整合進 compiler 開發流程本身——autotuning server、regression finder、backend fuzzer。這是面試題材，也是練習題材。

明年 CMU L3 這組和 Arm 的合作應該會再出幾篇（SME3 一旦出來、或 agent 系統學會 ZA-aware planning），值得追蹤。

---

## 參考來源

- [KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware (arXiv:2611.29590)](https://arxiv.org/abs/2611.29590)
- [KernelShift 專案頁](https://cmu-l3.github.io/kernel-shift/)
- [GitHub: cmu-l3/kernel-shift](https://github.com/cmu-l3/kernel-shift)
- Related: Dec 4 的 [kernel-agent-correctness-illusion-kernelbench](./kernel-agent-correctness-illusion-kernelbench-verified-oracle-mutation-audit-2026.md)（GPU 側 benchmark 的 correctness 審計問題）
- Related（未發布筆記）: Dec 5 「MLIR nano-kernels：Tiled DSL 在 CPU 端的 lowering 路徑」
- Related（未發布筆記）: Nov 2 「llama.cpp ARM 三個 fork 的分叉現況」
