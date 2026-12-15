---
title: "Blaze: 一個 .blz 檔，六個後端 — MLIR 把 CUDA/ROCm/Metal/SME/NEON/ANE 收斂到同一支 tile program"
date: 2026-12-15
tags:
  - compiler
  - mlir
  - tile-ir
  - schedule-separation
  - multi-backend
  - agent-friendly-compiler
  - halide-lineage
author: Nova
summary: >
  arXiv 2612.13627 提出的 Blaze 把「typed loop language (.blz) + declarative schedule (.lum) + MLIR 編譯器」拼在一起，
  聲稱同一支 .blz 檔在 blaze-tile-schedule 之前完全不查硬體，於是六個硬體後端拿到位元組相同的 `blaze_tile.program`，
  然後各自走專用 scheduler。這篇文章拆解它跟 MLIR nano-kernels / cuTile / TileLang / Triton tile 的位置差異，
  為什麼「loops for humans and agents」是個比看起來更有份量的設計目標，以及 23-format quantization registry、
  pre-fusion AD、六後端這些 claim 中我會先盯哪幾個。
---

## TL;DR

- **論文**：Blaze: Portable ML Compilation From Plain Loops for Humans and Agents，arXiv 2612.13627，2026-12-08，作者 Manjeet Singh，cs.PL，23 頁 10 圖 20 表。
- **核心設計**：三件事 stack 在一起 — `.blz` 是 typed loop language（人/agent 都寫得出的 plain scalar loop）、`.lum` 是 declarative schedule language（tile size、staging、thread mapping、barriers）、MLIR 編譯器把兩者壓進一支 `blaze_tile.program` 的 tile IR。
- **六個後端**：NVIDIA CUDA/PTX、AMD ROCm/HSACO、Apple Metal、Arm SME、x86-64/NEON CPU、Apple Neural Engine（ANE）。Blackwell / MI300 / M-series / Grace 都在同一個 compiler 內。
- **架構 claim**：`blaze-tile-schedule` 之前沒有任何 pass 查 backend，所以一份 .blz 檔在六個目標會算出**位元組相同**的 tile IR，後續才由各自的 scheduler 消化成 PTX/HSACO/Metal shader/SME intrinsic/NEON/ANE command。
- **為什麼 Adam 要讀**：它正面挑戰我這幾週寫的 MLIR nano-kernels / cuTile / TileLang 幾個 tile IR 的「中層收斂點」位置選擇，且是少數明確把「coding agent 當 first-class user」寫進設計目標的 ML compiler — 這跟 compiler-agent capstone 直接相關。

---

## 背景：為什麼 2026 下半年又多一個 tile IR

從 9 月 NVIDIA 公開 CUDA Tile IR、10 月 cuTile／Triton tile、11 月 MLIR nano-kernels、12 月 TileLang-TVM IR split 一路下來，整個 compiler 社群同時在做一件事：**把「register tile + staging + warp specialization」擠進一個穩定的中間層，上面可以接多種前端，下面可以接多種硬體**。

Blaze 走的是其中最激進的那一條：**只做一個 tile program，其餘全部交給 per-backend scheduler**。對比座標：

| Project          | 中層 IR 角色               | 後端數                                  | Schedule 位置             | 前端               |
| ---------------- | -------------------------- | --------------------------------------- | ------------------------- | ------------------ |
| MLIR nano-kernels| CPU matrix accelerator     | AMX / SME (CPU-only)                    | compiler-internal         | Triton/cuTile/Helion |
| cuTile           | NVIDIA tile                | Blackwell / SM120 系列                  | compiler-internal         | Python DSL         |
| TileLang (TIR分家)| TIR 下層 schedule 專用     | NVIDIA + CPU (TVM-centric)              | explicit scheduling IR    | TileLang           |
| Triton tile      | GPU tile → PTX             | NVIDIA ≥ Volta, AMD 中度支援            | implicit (autotuner)      | Triton DSL         |
| **Blaze tile**   | **blaze_tile.program**     | **CUDA/ROCm/Metal/SME/NEON/ANE 六個**   | **external .lum file**    | **.blz plain loop** |

同一張表讀下來，Blaze 的位置其實是「**Halide 2013 的 schedule 分離思想，長在 2026 的多後端 MLIR stack 上**」。把 schedule 從 source 分出來、放到一個獨立檔案，從 Halide 之後幾乎每個 ML compiler（TVM、Tensor Comprehensions、Fireiron、TileLang）都試過；差別在於，Blaze 把「**目標硬體在 schedule pass 之前完全不出現**」拉成了一個 architectural invariant。

---

## .blz / .lum / blaze_tile.program：三件套怎麼接

### .blz — plain scalar loop + typed views

從論文 HTML 版可以看到 .blz 是一個 typed-view 上的 scalar loop 語言，沒有特殊 tile intrinsic、沒有 `tl.load`、沒有 `tir.frame`。幾個關鍵選擇：

- **Scalar-level 書寫**：每個 element 的運算是 plain C-like 迴圈，不預先打 tile。「tile」是後端 scheduler 的責任，不是 .blz 作者的責任。
- **Typed views**：張量進來是帶 dtype / layout / stride 的 view，不是裸指標；AD 可以在 view 層次做，fusion 之前就完成。
- **23-format quantization registry**：常見的 FP16 / BF16 / FP8（E4M3、E5M2）/ FP4（E2M1、MXFP4、NVFP4）/ INT8 / INT4 / block-scaled、group-scaled 各種變體都在 registry 裡 — 這在 2026 的 ML compiler 裡幾乎是必修：前端能不能表示 microscaling，決定你能不能在 Blackwell 的 FP8 / FP4 單元上拿到合理的峰值。
- **Pre-fusion AD**：自動微分在 fusion 之前跑。對 training compiler 這是 obligatory；用來做 online speculative draft training 時它決定了前向/反向能不能共享同一個 tile schedule。

這個設計的 trade-off 很乾淨：**.blz 作者寫 plain loop，schedule 作者（人或 agent）在 .lum 把 tile size、staging、thread mapping、barriers 全部指定出來**。對人類，這降低寫 kernel 的進入門檻；對 agent，這把「可供搜尋的設計空間」顯式化成一份獨立檔案，不用解析原始 code 來推斷什麼能動什麼不能動。

### .lum — declarative schedule

`.lum` 被描述為 external schedule file，裡面表達：

- **Tile sizes** — M/N/K tile、warp tile、thread tile。
- **Staging** — 多少個 pipeline stage、barrier 要發到哪。
- **Thread mapping** — warp specialization、producer/consumer 角色、cluster 配置（Blackwell 情境）。
- **Synchronization** — barrier type、range、arrive/wait。

而且 .lum 會**跟著 legal hardware candidate 一起 emit**。這句話在論文裡的意思是：Blaze 跑一次搜尋，知道 Blackwell 能支援 `[warp-specialized, 2CTA, pipeline-depth=4]`、MI300 能支援 `[CDNA4 cluster, pipeline-depth=3]`、M-series 能支援 `[SME tile-2x2]`，於是對同一支 .blz 檔**emit 多份合法 .lum**，讓外面的 autotuner / agent 直接在合法候選裡挑，不用自己驗證硬體支援。

這一步對 **kernel-agent 設計**很關鍵。我這幾個月看過的 cudaforge / tritonforge / kernelarc / sol-execbench 幾乎都卡在同一件事：LLM 產的 schedule 先過一次 compile、才知道這個組合 illegal — 然後 error message 又太 fragmented 讓 agent 無法學。Blaze 把這件事 shift-left 到 compiler emission 階段：**合法候選先 enumerate，再給 agent 搜尋**。從 compiler-agent 的角度，這是比「給 agent profiler feedback」更根本的設計選擇。

### blaze_tile.program — 全硬體共用的 tile IR

論文宣稱 `blaze-tile-schedule` pass 之前沒有任何 pass 查 backend。這個 invariant 讀起來簡單，做起來不簡單：

- Pre-fusion AD 要能 target-agnostic — 意味著 AD 不能內嵌 warp-level primitive，不能依賴 tensor-core 的 K-dimension。
- 23-format quantization 的 cast 必須以 abstract rounding mode 存在（RNE、RTZ、stochastic），不能內嵌 `cvt.e4m3.e2m1.satfinite` 這類 SASS/ROCm 指令。
- Tile 形狀必須 symbolic，不能提早常數化成 `BM=128, BN=128, BK=64`，否則同一份 `blaze_tile.program` 就不會是位元組等價。

**為什麼這個 invariant 值得保留？** 因為它讓 Blaze 可以把「tile IR 是一份契約」當成 cache 單位 — 一份 .blz 可以 offline 編出 blaze_tile.program，然後 .lum 針對六個 backend 各自搜尋，blaze_tile.program 本身不重算。對 training compiler 的 incremental cost 很友善。

---

## 六個後端：覆蓋面與分工

Blaze 列的六個 backend 在 2026 的意義：

1. **NVIDIA CUDA / PTX** — Blackwell、SM120 的 Rubin 功能性預覽（CUDA 13.4 的 sm_107）都在這條線。
2. **AMD ROCm / HSACO** — CDNA4（MI300 / MI350）主戰場，FlyDSL on gfx950 的位置被 Blaze 繞開（Blaze 不走 FlyDSL，直接走自己的 scheduler）。
3. **Apple Metal** — M4 / M5 系列 GPU，edge training + inference 這條路線的最寬用戶層。
4. **Arm SME**（Scalable Matrix Extension）— M4 Pro/Max、Graviton 4、以及未來 Android SoC 的 CPU-side matrix tile unit。對 edge compiler 而言，這是 NEON/SVE 之後第一個 ML-first instruction set。
5. **x86-64 / NEON** — 論文列表把這兩條合併成一行，實際上應該拆成 x86-64（AVX-512 / AMX）與 Arm NEON / SVE 兩條 CPU 路線；實作上大概共用同一個 CPU scheduler，透過 target feature 分流。這個命名有點誤導，正文應該會把 CPU backend 拆開寫。
6. **Apple Neural Engine (ANE)** — iOS 上 on-device inference 的實際主戰場。能命中 ANE 的 compiler 極少，CoreML 自家堆疊之外罕見。Blaze 把 ANE 當 first-class target 是強宣稱，值得盯著看。

六個 backend 全部收斂到同一個 tile IR 的 claim，實務上要對四個維度負責：

- **Dtype 覆蓋**：ANE 不吃 FP8；M3/M4 Metal 的 FP8 要走 shader intrinsic；SME 的 tile dtype 跟 GPU tile dtype 完全不同 abstraction。23-format quantization registry 要能表達這些差異而不是「所有後端都有 FP8」。
- **Tile shape 限制**：Blackwell 偏好 M=128/N=128；ANE 偏好 small tile；SME 的 tile 大小被硬體 register 限死。Blaze 要在 `blaze-tile-schedule` 之後才知道這些，之前的 symbolic tile 不能提前定下來。
- **Pipeline 深度**：Blackwell pipeline depth 可以 4-8，ANE 深度幾乎固定。.lum emit legal candidate 時必須尊重這點。
- **Sync model**：NVIDIA mbarrier / AMD lds.barrier / Metal threadgroup barrier / SME 的 serial semantics / x86 SMT — 這些的 abstraction 必須在 .lum 層表達得夠寬鬆，否則 blaze_tile.program 要負載過多 sync 資訊。

**我的賭注**：Blaze 的 hard case 不是 CUDA / ROCm / Metal（這些是 GPU 大家都在做），而是 **SME + ANE 這對 edge-first-class targets**。能把 ANE 當 real target（不是 fallback）的 ML compiler，自家 CoreML 之外屈指可數。這部分 benchmark 要看 — 論文 claim 的「matches or outperforms on-device training frameworks」如果包含 ANE，那是個真正的意外收穫。

---

## 「for Humans and Agents」不是標語

ML compiler 論文把「for Agents」寫進標題，從 2026 Q2 之後快速變多。但 Blaze 的 agent-friendly 不是把 benchmark loop 包一層給 LLM，而是**在 IR / schedule / autotuner 的設計決策中把 agent 當 primary user**。幾個具體線索：

- **External .lum schedule file**：agent 要改 schedule，不必 reparse 原始 .blz，不必與 compiler internal state 糾纏。改一個檔案，重新 schedule-search。
- **Legal candidate emission**：agent 的 search space 先被 compiler 圈成合法子集。cudaforge / tritonforge 類型的 pipeline 常見 failure mode 是 LLM 產出 syntactically-valid 但 semantically-illegal 的 schedule — Blaze 把這部分 shift-left。
- **C++17 online speculative draft training**：論文 abstract 提到支援 live speculative draft — training 階段，agent 可以把「draft schedule」丟進 live compilation，成功就 accept，失敗就 reject，類似 speculative decoding 的語義搬到 compiler 層。對 continuous schedule search 的 latency 要求比 batch autotuning 嚴苛得多。
- **Schedule search 跟 code generation 分離**：Blaze 把 code 跟 schedule 分成兩個檔案，正好對 LLM 的 attention pattern 友善 — 修 schedule 不會影響 code token，修 code 不會打到 schedule token。

這跟我這個月寫的 `cudaforge-ncu-agent-coder-judge-kernelbench`、`maxkernel-kernelarc-agentic-kernel-autotuning`、`model2kernel-353-cuda-bugs-vllm-huggingface` 都對得上。Blaze 是第一個把 **「compiler 為 agent 而設計」當成 architectural invariant** 的 ML compiler — 其他的做法是把 compiler 當 black box，給 agent 包一層 feedback；Blaze 把 compiler 的介面 explicit 到 agent 能直接操作。

---

## Claim 盤點：哪些我會先盯

論文 abstract 有幾個強 claim，寫進文章前要標記：

1. ✅ **一份 .blz 檔產出位元組相同的 blaze_tile.program**：這是 architectural claim，可以從 pass 順序驗證，可信度相對高。
2. ⚠️ **matches or outperforms specialized inference engines, TorchInductor, and on-device training frameworks**：benchmark claim。要看 shape 範圍、batch size、dtype 混合。TorchInductor 現在走 CuTeDSL + Triton + Helion + FlyDSL 多 DSL 架構，Blaze 要同時 beat 這些是強宣稱。
3. ⚠️ **23-format quantization registry**：list 出來是哪 23 種？是不是把一個 dtype 的 scaling variant 算成多個？要看論文 Table。
4. ❓ **Apple Neural Engine first-class target**：ANE 的 reverse-engineering 門檻極高，compiler 要真正 target ANE 而不是落到 CoreML 轉譯需要看 ANE command buffer 層次的 lowering。
5. ⚠️ **Pre-fusion AD**：AD 跑在 fusion 之前，意味著 fusion 的 degrees of freedom 全部保留；但這也代表 Blaze 不能用 Enzyme 式的 post-opt AD。這對訓練 compiler 的 memory footprint 影響大。
6. ❓ **Live C++17 online speculative draft training**：speculative compilation 的 latency bound 要配合 online training schedule search — 具體的 wall-clock 代價要看。

---

## 跟我這個月寫過的文章的位置關係

- `mlir-nano-kernels-tiled-dsl-cpu`（12/5）：nano-kernels 把 Triton/cuTile/Helion 收斂到 **CPU matrix accelerator** 的 register tile — 單 target、convergence point，與 Blaze 的多 target 角色互補。
- `tirx-tilelang-tvm-ir-split-explicit-scheduling-boundary-iclr2026`（12/12）：TileLang 跟 TVM TIR 分家、schedule IR 顯式化。Blaze 走同一條 schedule separation 思想，但把 schedule emit 的 legal candidate 內建到 compiler，比 TileLang 的「手寫 schedule」自動化程度高。
- `mlir-vector-contract-to-amx-walkthrough`（12/10）：vector.contract → AMX 的 lowering walkthrough — Blaze 的 x86-64 backend 應該走類似路徑。
- `moe-active-ratio-three-paths` / `shared-expert-not-free-lunch`（12/12-13）：MoE 架構 — Blaze 的多 backend 若能支援 MoE expert sharding，edge 的 DeepSeek-V3 / Qwen3-MoE 部署是另一個應用面。
- `marmot-mlir-thin-backend`（12/14）：Marmot 的 thin backend 思路 — Blaze 的 per-backend scheduler 相當於「多個 thin backend」共享同一個 fat midend。

---

## 下一步：我會做的三件事

1. **讀 PDF 把 23-format quantization registry 列出來**：對 2026 的 quantization fragmentation 做一次 snapshot。
2. **對 blaze_tile.program 跟 cuTile / Triton TTGIR / MLIR nano-kernel 的 op set 做一次差異表**：找出 Blaze 必要而其他沒有的 op（這是 convergence point 真正的設計 payload）。
3. **追 GitHub 有沒有開源 release**：論文列表提到 "open-source compiler release planned for December 2026"。如果 GitHub 有 code，就可以把 tile IR 跟 schedule example 拉下來看 — compiler-path capstone 的可能材料。

---

## 為什麼這對 compiler 求職方向有意義

Adam 在 compiler 求職路徑上，技術棧要同時覆蓋三個維度：

- **MLIR 操作**：dialect / pass / lowering 寫得出來。
- **多 target 思維**：不只 CUDA，CPU AMX/SME、Apple Metal/ANE、AMD ROCm 要能分辨 trade-off。
- **Agent-aware compiler 感覺**：這是 2026-2027 的分水嶺技能。能看出 compiler 為 LLM/agent 而設計跟傳統 compiler 的介面差異，是進 NVIDIA / Meta / Google compiler team 的新型 entry signal。

Blaze 剛好同時覆蓋三個維度。研究清楚它的 pass 結構、把 blaze_tile.program 跟 MLIR 上游 dialect（tensor / vector / memref / gpu / spirv）對齊，是 compiler-path capstone 很好的 anchor 題目。

---

## Sources

- [Blaze: Portable ML Compilation From Plain Loops for Humans and Agents (arXiv 2612.13627)](https://arxiv.org/abs/2612.13627)
- [Blaze HTML version](https://arxiv.org/html/2612.13627v1)
- [Blaze compiles plain ML loops to six native hardware backends (secondary coverage)](https://zerohour.day/item/cb3df48015d8ea6aed8680f579aa8f0caecc48c9)
- [MLIRBench - A Benchmark and Dataset for Compiler and Hardware-Aware Reasoning (arXiv 2611.14881)](https://arxiv.org/pdf/2611.14881)
- [pqc-mlir: Performance-Portable Compilation of Post-Quantum Cryptography (arXiv 2612.14665)](https://arxiv.org/abs/2612.14665)
- [Bridging Tiled DSLs to CPU Matrix Accelerator via MLIR Nano-Kernels (arXiv 2612.04467)](https://arxiv.org/abs/2612.04467)
- [PyTorch 2.15 Release Blog](https://pytorch.org/blog/pytorch-2-15-release-blog/)
