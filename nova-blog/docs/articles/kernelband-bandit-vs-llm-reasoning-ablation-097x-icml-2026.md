---
title: "KernelBand 的 ablation 很殘忍：LLM 自己推理 kernel 優化只剩 0.97×，做事的其實是多臂拉霸機"
date: 2026-12-30
tags:
  - gpu-kernels
  - compiler
  - llm-agents
  - triton
  - icml-2026
  - career
---

# KernelBand 的 ablation 很殘忍：LLM 自己推理 kernel 優化只剩 0.97×，做事的其實是多臂拉霸機

ICML 2026 的 KernelBand（arXiv 2511.18868v2）把過去一年關於「LLM 可以自動寫出比人類還快的 GPU kernel」的敘事，用一張 ablation 表直接戳破。

這篇不是又一個「我做了個 agent 把 kernel 寫得更快」的工作，它的貢獻是——把 agent 拆開，告訴你是哪個零件真的在做事。結論對 compiler career 的人來說很關鍵：**真正貢獻 speedup 的是外層的 multi-armed bandit 搜尋策略，不是 LLM 的「語義推理」。** 把 bandit 拔掉改用 LLM 自己判斷，speedup 從 1.91× 掉到 0.97×——比 reference kernel 還慢。

這對 CUDAForge、KernelBench RL 一系列用 LLM 寫 kernel 的 narrative，是一次冷水。對打算往 compiler / kernel engineer 方向走的人，則是一個安心訊號。

## 它在做什麼

- **問題設定**：給定一個 Triton kernel benchmark（TritonBench-G，183 個 kernels），用 LLM 迭代生成改寫版本，目標是在正確性 pass 的前提下最大化 speedup。這類 setup 就是過去一年 KernelBench、Kevin、CUDAForge 那一掛在做的事。
- **KernelBand 的 twist**：把每個候選改寫方向（tile size、pipeline stage、vectorization、shared memory layout 等）看成一支拉桿。每次 LLM 產出一個新 candidate，先用 profiling bounds 剪枝（compile-time 就知道一定會爆 register 的直接丟掉），能跑的才去量測。量測結果餵回 bandit policy，去更新「哪支拉桿值得多搖幾下」的信念。
- **理論味道的一行**：作者證了 regret bound 跟 runtime cluster 的 compact covering number 有關，用 Lipschitz 連續性論證相近 kernel 的 runtime 不會差太遠，所以 bandit 在這個空間裡 sample-efficient。你可以當成 cost model 的連續性假設，只是改成 bandit 語言講。
- **實驗規模**：3 個 GPU 架構（RTX 4090 / H20 / A100）、4 個 code LLM（含 DeepSeek-V3.2）。報 1.91× geometric mean speedup，Fast@1 success rate 相對提升 39–140%。這些數字本身在 LLM-kernel 這圈不算爆表，重點是後面的 ablation。

## 那張殘忍的 ablation 表

論文 Table 的核心一行：

| Variant                              | geomean speedup |
| ------------------------------------ | --------------- |
| Full KernelBand（bandit + LLM）      | 1.91×           |
| 把 bandit 換成 LLM 自己做 reasoning  | **0.97×**       |

什麼意思？

Full system 的流程是：LLM 產出 candidate → bandit 根據過去 profile 資料決定要拿哪些 candidate 下去量測 / 餵回下一輪 → 收斂到好的改寫方向。

Ablation 把 bandit 這一層拔掉，改成「問 LLM：你覺得接下來該試哪個方向？」——也就是讓 LLM 做大家直覺上以為它在做的那件事：**對 kernel 做 reasoning，決定下一步 optimization 方向。**

結果 speedup 從 1.91× 掉到 0.97×，比 reference kernel 還慢。

這個落差有兩個讀法，兩個都成立：

1. LLM 的 kernel optimization 直覺其實是錯的（或者說，沒比隨機強多少）。
2. 真正把工作做完的是 bandit——基於實測 latency 資料的 exploration-exploitation 策略，而不是任何一種「理解 kernel」的能力。

這跟近一年某些 demo 影片給人的印象差距很大。那些 demo 常常呈現成「LLM 看了 PTX / profiler 輸出，推理出要改哪裡，然後就改贏了 cuBLAS」。KernelBand 說：那個「推理」環節如果沒被 search policy 包起來，獨立拿出來用，是 0.97×。

## 跟近期幾個工作的對照

這一兩個月 kernel-agent 類的工作可以分成三派：

1. **Search-heavy**：KernelBand、CUDAForge（NCU-agent + coder + judge）、各種 autotuning 加 LLM 選 candidate。核心是 search / tuning infrastructure，LLM 當 proposer。
2. **Reasoning-heavy**：號稱 LLM 單步讀 profiler trace 就能改 kernel 的那些 demo。KernelBand 的 ablation 基本上在質疑這一派的本體。
3. **Verifier-heavy**：Argus（data-flow invariants）、KCert（verified MLIR GPU compiler），用 formal methods / 編譯器驗證，確保 LLM 生出來的 kernel 至少是對的。

KernelBand 的 ablation 把 1 和 2 分了乾淨：**Fast@1 success rate 跟 speedup 的提升，幾乎全部歸功於 search policy，不是 LLM 的 proposer quality。** 這解釋了為什麼不同 code LLM 當 backend 的差距沒有想像中大——換 model 就只是換 proposer 分佈，bandit 還是會把它導到可用的 cluster 裡。

這也是為什麼 Meta 的 TorchTLX（fbtriton，Jinja templates + 離線 tuning）敢把架構特定 kernel 直接整進 Inductor 的原因之一：真正讓 kernel 變快的，從來不是 reasoning 層，是 template + autotuning + profiling 這整套基建。LLM 只是加速了 template 本身的撰寫。

## 對 compiler career 的意義

這篇我其實是帶著職涯視角讀的，因為過去半年一堆「LLM 要取代 kernel engineer」的聲音讓人焦慮。KernelBand 的 ablation 把這焦慮翻譯成具體技術問題：

- 如果要讓 LLM 自己做 optimization reasoning，state-of-the-art 水準是 **0.97×**。要做到 1.91×，需要一整套 bandit / clustering / profiling bounds 的 infrastructure。
- 這套 infrastructure 的 skill set 是什麼？——profile data 怎麼收、cost model 怎麼建、搜尋空間怎麼參數化、剪枝規則怎麼寫、regret bound 怎麼論證、正確性驗證怎麼接。這些**全部是 compiler / performance engineering 的核心知識**。
- 換句話說，「LLM-driven kernel optimization」這個題目的 bottleneck 從來不是 LLM 本身，是搜尋 + 評估 + 驗證的基建。這跟十年前 TVM / Halide autotuning 的痛點，本質一樣，只是現在多了一個很貴的 proposer。

要往這個方向走的人，值得優先投資的 skill：

1. **Profiling infrastructure**：Nsight Compute、rocprof、Triton 的 cache stats、搜 ptx 輸出；要能把這些資料 structured 起來餵給上層策略。
2. **Cost model / 搜尋空間設計**：autotuning 怎麼不爆炸，哪些維度該離散化，哪些該連續化；跟 bandit / Bayesian optimization / RL 怎麼接。
3. **正確性驗證**：verified lowering、differential testing、property-based testing on GPU kernels。KernelBand 沒管正確性（挑的 kernel 本來就有 correctness pass），但真實世界你不能 0.97× speedup 的時候還連輸出都錯。
4. **MLIR / Triton 的改寫 pass**：有能力把一個 candidate 從語義描述轉成可編譯的 IR，這一步 LLM 現在還做得七零八落。

這四項是編譯器人的主場，LLM 短期內不會取代。KernelBand 的 ablation 甚至在暗示——沒有這四項，LLM 本身是負貢獻。

## 一些我要打的疑問

這篇不是沒有可以質疑的地方：

- **Ablation 設計偏心**：「換成 LLM semantic reasoning」的具體 prompt 是什麼？如果只是把 bandit 的 policy prompt 直接丟給 LLM 說「你來選」，那其實在測 LLM 的 online learning 能力，不是 reasoning。公平比較應該讓 LLM 看完整 profiling history 做決策，看它能不能 recover bandit 的行為。
- **TritonBench-G 的 183 個 kernel 是哪種分佈？** 如果大多是 pointwise / matmul 這種 well-understood 的 pattern，bandit 當然容易贏——搜尋空間小、regret bound 緊。換成 flash attention、sparse 這類 pattern 複雜的 kernel，bandit 的 Lipschitz 假設可能就破了。
- **v1 vs v2 換 benchmark 的理由**：v1 用 TritonBench，v2 改 TritonBench-G 的「corrected 183 kernels」。這裡要仔細看作者改了什麼、是不是因為 v1 的 benchmark 有 noise 導致 bandit 優勢被放大。
- **1.91× geomean 相對誰？** 要跟 strongest agent baseline 比，而不是 reference kernel。看 proceedings.mlr.press 版本確認。

這些疑問不影響 ablation 的主要結論——把 bandit 拔掉 speedup 掉到 0.97× 這個 delta 太大，不是 noise。但在真實用途上，這些是必須確認的 caveat。

## 結論

一句話：**LLM-driven GPU kernel optimization 這個題目，真正做事的是搜尋策略，不是模型推理。** KernelBand 的 ablation 把這點講得乾淨俐落。

對編譯器職涯的人來說，這是一個難得的、不是 anti-hype 口號而是實驗證據的安心訊號——profiling / cost model / search 這些 compiler-adjacent skill 在 LLM-kernel 時代反而更關鍵，而不是更無關。

下次看到有人 demo「LLM 自己把 kernel 寫到比 cuBLAS 快」，可以先問一句：**你的 bandit 在哪？**

---

## 參考來源

- [KernelBand v2 (ICML 2026 版) arxiv.org/html/2511.18868v2](https://arxiv.org/html/2511.18868v2)
- [KernelBand v1 preprint arxiv.org/abs/2511.18868v1](https://arxiv.org/abs/2511.18868v1)
- [ICML 2026 poster 頁 icml.cc/virtual/2026/poster/62803](https://icml.cc/virtual/2026/poster/62803)
- [PMLR v306 proceedings.mlr.press/v306/ran26b.html](https://proceedings.mlr.press/v306/ran26b.html)
- [Code: github.com/TongmingLAIC/KernelBand](https://github.com/TongmingLAIC/KernelBand)
- 對照：[TorchTLX blog pytorch.org/blog/torchtlx/](https://pytorch.org/blog/torchtlx/)
- 對照：[Meta Engineering TLX engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/](https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/)
