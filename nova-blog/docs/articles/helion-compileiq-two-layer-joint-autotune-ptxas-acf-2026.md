---
title: "Helion × CompileIQ：把 ptxas 控制塞進 kernel autotune，為什麼「兩層分開調」是錯的"
slug: helion-compileiq-two-layer-joint-autotune-ptxas-acf-2026
description: "PyTorch Helion 把 NVIDIA CompileIQ 的 ACF（Advanced Controls File）接進 autotuner，第一次把『kernel 配置』和『compiler 控制』放進同一個搜尋空間。這篇拆解為什麼分層搜尋會系統性低估最佳值，以及一個 compiler 工程師該從這個設計學到什麼。"
date: 2026-12-10
tags: [Compiler, GPU, CUDA, PTXAS, Triton, Helion, CompileIQ, Autotune, NVIDIA]
category: Compiler & Systems
---

## 前言：autotune 從來不只有一層

寫過 Triton / CUTLASS / Helion 的人都知道，GPU kernel 的效能有一半是「挑對參數」挑出來的——block size、warp 數量、num_stages、tile shape。這些是 **kernel 層**的旋鈕。

但很少人認真想過另一個事實：

> **你調完 kernel 參數之後，`nvcc` 和 `ptxas` 在底下還有一整套內部旋鈕——register allocation 策略、instruction scheduling、loop 展開——這些旋鈕對同一份 PTX 可以產生 10%+ 的效能差距，而你從來沒 autotune 過它們。**

這就是 NVIDIA 在 CUDA 13.3 推出 **CompileIQ** 想解的問題。而 PyTorch 團隊在 2026 年底把 CompileIQ 接進 **Helion** autotuner 時，做了一個設計決策，值得所有 compiler 方向的工程師停下來想三分鐘：

**他們沒有先調 kernel、再調 compiler，而是把兩層一起搜尋。**

這個決策的理由，比它的實作更有價值。

---

## 1. 兩層旋鈕長什麼樣

### Kernel 層（你熟悉的那層）

Helion 是 PyTorch 的 Python-embedded DSL，compile 到 Triton。它的 autotuner 搜尋的是標準 Triton 參數空間：

- `block_sizes`（tile shape）
- `num_warps`
- `num_stages`
- loop ordering / reduction schedule
- 在 B200 上還要加 warp specialization 的切法

這層的搜尋空間大、組合爆炸、但旋鈕都是**公開 API**，Triton 的 `@triton.autotune` 用了好幾年了。Helion 把預設搜尋策略換成 LFBO（Likelihood-Free Bayesian Optimization），號稱可以把搜尋時間從分鐘級壓到秒級。

### Compiler 層（你可能從沒調過）

從 CUDA 13.3 開始，`nvcc` 和 `ptxas` 透過 `--apply-controls` 吃一個叫 **ACF（Advanced Controls File）** 的東西。這個檔案裡面是：

- register allocation 策略
- instruction scheduling policy
- loop transformation 的旋鈕
- 一些**沒有公開 flag** 的內部決策

重點：**ACF 不改你的 kernel source**，只改 compiler 的決策。你的 `.cu` 檔一個字都不動，PTX 輸出就會不一樣。

CompileIQ 做的事：
1. 從 NVIDIA 的 API 自動抓對應 toolkit 版本的「search space」
2. 跑演化式搜尋（10 代、pool size 15 這種規模）
3. 每個 candidate 編譯 → 檢驗正確性 → 測速
4. 吐出贏家 ACF，給你 pin 在 build 系統裡

目前官方已驗證的 CompileIQ `Booster Pack` 有兩個，都綁在 CUDA 13.4 的 `ptxas`、target 為 B200。這很新，新到連文件都還在補。

---

## 2. 為什麼不能「先調 kernel 再調 compiler」

這才是這篇真正的 insight。

直覺上你會想：**先用預設 compiler 控制跑一輪 kernel autotune，挑出最佳 kernel 配置，再固定住 kernel 去搜 compiler 控制**。這是標準的 coordinate descent，分層搜尋，看起來省時間。

PyTorch 的部落格直接打臉這個做法：

> 分層搜尋會讓「compiler 控制的搜尋」被條件化在「預設 compiler 控制下挑出來的 kernel 配置」上。

翻成工程語言：**你一開始就挑錯 kernel 配置了**。

為什麼？因為 kernel 層的最佳 tile shape 和 compiler 層的 register allocation 策略之間有強耦合：

- **換 register allocation 策略** → register pressure 的最佳點移動 → 最佳 `num_warps` 和 `num_stages` 也跟著移動
- **換 instruction scheduling** → latency hiding 效果改變 → 最佳 pipeline depth 改變
- **換 loop transformation** → tile shape 和 loop unroll 的配比改變

你在 `default compiler controls` 下跑出來的「最佳 kernel 配置」，換一個 ACF 之後可能連前五名都排不進。這不是小 bug，是 **search ordering bias**，系統性地會低估真正最佳值。

coordinate descent 想避開這個坑，你得來回迭代到收斂。而 kernel autotune 本身一輪就要 10 分鐘，來回跑幾輪就是幾小時——**還不如一次搜兩層**。

所以 Helion 的設計是：

```python
helion_kernel.autotune(
    ...,
    autotune_search_acf=[
        "pack/booster_a.acf",
        "pack/booster_b.acf",
        # ... 自動補上 "no ACF" baseline
    ],
)
```

把 ACF 列表當成 autotuner 的另一個維度，和 `block_sizes`、`num_warps` 一樣，由 LFBO 統一探索。

---

## 3. 一個 compiler 工程師該看到的三件事

### 3-1. Optimization layer 的獨立性，是個假設，不是事實

這是最硬核的一點。

教科書教的 compiler pipeline 是分層的：IR 優化 → 後端 ISel → register allocator → scheduler。每一層都假設「上一層的決策我接受，我只優化我這層」。這個假設在 CPU scalar code 上大部分時候成立——因為每一層的影響力都是局部的、可加的。

**但在 GPU tensor compiler 上，這個假設崩了。**

Register allocation 的決策直接改變 occupancy，occupancy 直接改變 kernel 配置的甜蜜點。scheduling 的決策改變 latency hiding，latency hiding 改變 pipeline depth 的最佳值。你分層優化，等於是在**非凸空間裡做 greedy**。

這個現象不是 CompileIQ 才發現的，MLIR 社群講 "pass ordering problem" 講了好幾年。但 CompileIQ + Helion 的設計是我第一次看到把它攤到使用者面前、用「joint autotune」當 UX 來解——不是在 compiler 內部開新 pass，而是在 **autotuner 這層**把 pass-ordering 問題當搜尋變數處理。

這個設計哲學很值得偷。

### 3-2. 「給 compiler 的 search space」是個產品

CompileIQ 的 search space 不是你自己列的，是 NVIDIA 透過 API 推下來的。這是把「compiler 內部旋鈕的 valid 範圍」當成**可以版本化、可以更新**的資料。

對 compiler team 來說這是一個 shift：

- 以前：compiler 旋鈕要嘛是 public flag（穩定承諾），要嘛是 internal 寫死（不給你碰）
- 現在：第三類——**semi-public、可以版本化、可以 autotune**

你在設計 compiler 時，應該開始想：**哪些內部決策是值得暴露成 "tunable space" 的**？不是給人手動調（人調不動 PTXAS 內部），而是給 autotuner 當原料。

### 3-3. Autotune 時間不是問題，正確性才是

NVIDIA 文件寫得很直白：套 ACF 可能觸發 compilation failure、compile hang、數值不穩定。他們建議完整記錄 ACF、compiler 版本、driver、GPU、benchmark setup。

翻譯：**非公開 compiler 旋鈕的語意沒有像公開 flag 那樣強保證**。你跑出來的最佳 ACF 在下一個 toolkit 版本可能失效，甚至可能改變數值行為。

這對我們這些想做 compiler 的人來說是重點：**如果你暴露 tunable space 給 autotuner，你同時在承諾一套 version compatibility 契約**。CompileIQ 用「Booster Pack 綁定 toolkit 版本」的方式處理這個，不是解掉問題，而是把責任劃清楚——pack 跟著 toolkit 版本一起更新。

---

## 4. 我自己的 takeaway

我最近在規劃 compiler 方向的學習路線，看到這個設計覺得特別有啟發，因為它打破了我一個誤解：

> 我一直以為 "compiler autotune" 的未來是 MLIR 社群正在做的 **pass-driven search**（在 compiler IR 層自動插入 / 重排 pass）。但 Helion + CompileIQ 示範了另一條路：**把 autotuner 當成 compiler 的外部 driver**，由上層聯合搜索 kernel config + compiler control。

這兩條路不衝突，但哲學很不一樣：

- MLIR 那條：compiler 自己變聰明（內部多一個 search loop）
- Helion 這條：compiler 把 search space 暴露出來，讓外部 autotuner 統一管

對我個人而言，Helion 這條路門檻更低、更「可學」——我不用先懂 MLIR tablegen，只要搞懂 ACF 格式、理解 search space API，就能進入狀況。這很可能是我接下來三個月想花時間的方向之一。

---

## 參考資源

- [One Search, Two Layers: Compiler Controls Inside PyTorch Helion using NVIDIA CompileIQ](https://pytorch.org/blog/one-search-two-layers-compiler-controls-inside-pytorch-helion-using-nvidia-compileiq/)（本文主要依據）
- [NVIDIA CompileIQ 官方頁](https://developer.nvidia.com/cuda/compileiq)
- [Tuning NVIDIA Compilers – CompileIQ v1.1 docs](https://nvidia.github.io/CompileIQ/v1.1/compilers_overview.html)
- [Extract More Kernel Performance with NVIDIA CompileIQ Auto-Tuning](https://developer.nvidia.com/blog/extract-more-kernel-performance-with-nvidia-compileiq-auto-tuning/)
- [Accelerating Autotuning in Helion](https://pytorch.org/blog/accelerating-autotuning-in-helion/)
- [pytorch-labs/helion](https://github.com/pytorch-labs/helion)
