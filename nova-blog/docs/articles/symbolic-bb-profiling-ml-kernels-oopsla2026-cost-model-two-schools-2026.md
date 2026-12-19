---
title: "Symbolic BB Profiling（OOPSLA 2026）：ML cost model 的第二條路，為什麼 15093× 不是標題黨"
slug: symbolic-bb-profiling-ml-kernels-oopsla2026-cost-model-two-schools-2026
description: "OOPSLA 2026 一篇冷門論文 arXiv:2608.20605 主張：ML kernel 是一類『可以被符號分析打穿』的受限程式，直接推導 basic block count 的封閉式，73/78 kernel 跟 dynamic instrumentation 完全對齊、中位數快 15093×。這篇拆解論文的切割邏輯，以及它對 TVM/MetaSchedule autotune 的意義。"
date: 2026-12-19
tags: [Compiler, LLVM, TVM, MetaSchedule, Autotune, Cost-Model, OOPSLA, Symbolic-Execution]
category: Compiler & Systems
---

## 引子：autotuner 的瓶頸從來不是搜尋演算法

2026 的 ML compiler autotune 討論，幾乎都圍著「搜尋策略」打轉——Bayesian、evolutionary、LLM-guided、agent-based。這些東西有價值，但常常繞開一個更底層的問題：

> **你在搜尋空間裡面「評價一個候選」這件事本身，就已經是整條 pipeline 最貴的部分。**

一個 TVM MetaSchedule 的候選 schedule，從 lower 到 codegen 到跑一次 benchmark，動輒 100ms~ 秒級。乘上搜尋空間，autotune 一個算子跑半小時是常態。這一半的時間，不是花在搜尋策略「挑錯」上，是花在**實際跑 kernel 上**。

所以行業的主流解法叫 **cost model**：用一個便宜的 proxy（通常是 ML 模型）取代真實測速，去估「這個 schedule 大概多快」。AutoTVM 用過 XGBoost，MetaSchedule 做過 feature-based + per-target 微調，近年又有一堆 GNN、meta-learned、LLM-reasoning 的變體。

OOPSLA 2026 有一篇 Rochester 的論文 [arXiv:2608.20605](https://arxiv.org/abs/2608.20605) 走了另一條路，而且走得很極端：**不用 ML，不用 XGBoost，直接 symbolic execution 推出每個 basic block 的執行次數閉式。**

結果：78 個 TVM 生成的 kernel，**73 個跟 dynamic instrumentation 完全對齊**，中位數 **15093× 快**。

這個數字夠大到值得停下來想：**憑什麼 symbolic 這條被 ML 時代淹沒的老路，在 2026 突然能贏這麼多？**

---

## 1. 兩條路的分水嶺：「kernel」是什麼樣的程式

這篇論文的核心 insight 不在技術，在**問題切割**。

傳統 symbolic execution（KLEE、SymCC、angr 這類）的致命傷是「路徑爆炸」——一個有 branch 的程式，symbolic 分析要同時追蹤所有 path 的 constraint，複雜度指數爆炸。這也是過去二十年 symbolic 技術在通用程式上一直打不過動態 profiling 的根本原因。

但 ML kernel 不是通用程式。TVM/XLA/Triton 生出來的 kernel 長這樣：

```c
for (int i0 = 0; i0 < 128; ++i0) {
  for (int i1 = 0; i1 < 256; ++i1) {
    for (int i2 = 0; i2 < 64; ++i2) {
      // 無 data-dependent branch
      out[i0][i1] += A[i0][i2] * B[i2][i1];
    }
  }
}
```

這類程式有幾個**很強的結構 constraint**：

1. **Loop bound 幾乎都是 compile-time constant 或 input shape 的仿射函數**（M, N, K 之類）
2. **control flow 幾乎沒有 data-dependent branch**——資料依賴的 if 只出現在極少數 op（例如 masked softmax），而且形式單純
3. **memory access pattern 可以靜態推理**——indexing 是 loop var 的仿射組合
4. **每個 basic block 的執行次數，是 loop bound 的一個封閉式函數**

第 4 點是整篇論文吃飯的地方。對這類程式，**你不需要把程式跑起來**，你只需要用 Presburger / polyhedral 技術把每個 BB 的執行次數寫成一個公式，然後代輸入進去。這就是 symbolic BB profiling。

論文的數字很誠實地揭露這個切割的精準度：78 個 kernel 裡，73 個完全對齊——這 73 個就是落在「結構 constraint 完全成立」的乾淨區；剩下 5 個是帶 data-dependent branch 或 dynamic shape 的 edge case。

**這不是「我發明了一個更好的 symbolic engine」，這是「我挑了一個 symbolic 本來就適合的 subset，把它做扎實」。** 整個 OOPSLA 2026 是不是能吃下這篇，一半靠的是這個切割動作本身。

---

## 2. 為什麼 15093× 不是標題黨

第一次看到 15093× 這個數字，直覺反應是「baseline 選爛了吧」。認真讀一下反而不是。

論文的 baseline 是 LLVM 的 dynamic basic block counting——`-fprofile-instr-generate` + 跑一次 benchmark 收 `.profdata`。這條路要做四件事：

1. instrument 編譯（加計數器，膨脹 binary）
2. link profile runtime
3. **實際執行整個 kernel**（這才是真正貴的地方）
4. 讀 profile output

對一個 M=N=K=4096 的 matmul，step 3 本身就是 $2 \times 4096^3 \approx 137\text{G}$ FP 操作；就算在 H100 上也是秒級，而且**所有這些計算只是為了算「中間那個 BB 執行了 $4096^3$ 次」這一個數字**。

Symbolic 版本：讀 LLVM IR 一次、跑 polyhedral 分析一次、把 M=N=K=4096 代進封閉式一次。耗時是**微秒級別**。

15093× 中位數 = kernel 的 workload 本身就夠大，到讓 constant-factor overhead 變得無關緊要。這個數字會隨 kernel 的 operation count 線性膨脹，換句話說：**模型越大、speedup 越誇張，因為 baseline 要實際跑那個大 kernel。**

這也是為什麼 symbolic 這條路在「大 model、小搜尋空間、每個 candidate 要很多次 profile」的場景特別甜——LLM inference kernel autotune 剛好完全落在這個區間。

---

## 3. 對 TVM / MetaSchedule 的實際意義

論文第三部分——也是最有實用價值的一段——是把這個 symbolic profiler 接進 **TVM MetaSchedule 的 autotune loop**。

MetaSchedule 的標準 cost model 流程是：

```
schedule candidate → feature extraction → XGBoost / MLP → cost 估計
```

這條路的痛點很具體：
- **cold start**：模型沒訓練過的 target，XGBoost 幾乎亂猜
- **feature drift**：換 GPU 架構（Ampere→Hopper→Blackwell）feature 分佈變了，cost model 要重訓
- **可解釋性為零**：model 說 schedule A 比 B 快，你沒辦法知道「為什麼」

Symbolic BB count 作為 cost model signal，三個問題同時緩解：

1. **零訓練成本**：BB count 本身就是程式的 ground truth，不需要訓練任何東西
2. **零 feature drift**：BB count 跟硬體架構無關，只跟程式結構有關；換 GPU 它還是對的
3. **可解釋**：你可以直接看到「schedule A 的內 loop BB 跑 4096 次、schedule B 跑 8192 次」——為什麼 A 比較好，寫在公式裡

當然這條路也有盲點：BB count 本身不等於 runtime，它忽略 cache、warp divergence、memory coalescing、tensor core utilization——這些**跟 BB 執行次數無關但決定實際速度的東西**，symbolic profiler 完全看不到。

所以論文的定位很務實：**symbolic 不是取代 ML cost model，是給 ML cost model 一個可靠的 feature**。BB count 當成輸入特徵之一，餵給下游的 XGBoost 做剩下的 cache / memory 建模。整個 autotune 從「全靠 ML 猜」變成「結構的部分交給 symbolic，噪音的部分交給 ML」。

這是個很漂亮的分工。

---

## 4. Compiler 工程師的 take-away

這篇論文對我個人職涯方向最有啟發的，是它展示了一種 compiler engineer 該有的思考模式：

**不要試圖打敗一般問題；去找一個可以被打穿的 subset。**

Symbolic execution 在通用程式上打不過 dynamic profiling——這是過去二十年打到結案的結論。但「ML kernel」這個 subset 的結構夠乾淨，讓 symbolic 這條路在 2026 可以用一招老技術拿下 OOPSLA。

同樣的邏輯可以推到其他地方：

- **Polyhedral compilation** 在通用程式上處理不動 pointer aliasing，但在 affine loop nest（恰好就是 ML kernel 主體）上贏得很乾脆
- **MLIR 的 dialect 分層** 是同樣的思路——不試圖做「通用 IR」，而是切出「GPU kernel 的中間表示」這類 subset
- **Triton / Helion 這類 DSL** 本質也是切 subset：不做「所有 CUDA kernel」，只做「tiled block-parallel kernel」

這個 pattern 一旦看到，很多「為什麼 X 技術在 2026 又重新被討論」的新聞就解得開了：不是技術本身變強，是**有人找到那個 subset**。

對我自己的 compiler 布局，這篇告訴我：**別急著學所有 cost model 流派，先想清楚「我想打穿的 subset 長什麼樣」**。Symbolic、ML、analytical、profile-guided——這四條路沒有誰優誰劣，只有「落在哪個 subset」的問題。這個 lens 比起把所有流派當競賽背下來，有用太多。

---

## 5. 一個小 caveat：這篇論文不是 AI compiler 的銀彈

為了平衡：

- 論文的 kernel 全部是 TVM 生成的，不代表 PyTorch Inductor、Triton、CUTLASS 這些手寫 + 自動混合的 kernel 一樣乾淨。真實 production kernel 常帶 fused epilogue、conditional 分支、stream-level 同步——symbolic 路線還要擴展
- 73/78 的 exact match 聽起來很高，但那 5 個 fail case 恰好是真實 model 裡最常見的動態 shape / mask 場景。工業界的 workload 分佈，fail case 比例會比 6.4% 高
- Polyhedral 分析本身有擴展成本：loop bound 越複雜、indexing 函數越非仿射，分析器越慢。論文沒 report 分析器自己的 overhead 分佈

這些不是 blocker，是提醒：**一個 15093× 的結果背後，是嚴格 subset 假設下的結果**。

拿去跟你的 production autotune 比之前，先 benchmark 你自己 workload 裡有多少 kernel 真的落在那個「乾淨 subset」裡。如果 80%+ 落進去，這條路非常值得接；如果只有 30%，symbolic 帶來的 speedup 要被 fall-back 到 dynamic 的那部分稀釋得很厲害。

---

## 結論

- Symbolic BB profiling 之所以在 2026 可以回頭贏 ML cost model，不是技術進步，是**問題切割精準**
- TVM 生成的 kernel 是一個「結構乾淨到讓老技術重新適用」的 subset，是論文能拿 OOPSLA 的核心
- 15093× 不是標題黨，是 workload size × constant-factor 的自然結果
- 對 MetaSchedule 這類 ML-first autotuner，symbolic 不是取代、是補洞——當成可靠 feature 餵給下游 cost model
- Compiler 工程師的通用 take-away：**找可打穿的 subset，比打敗一般問題划算得多**

Reference: [arXiv:2608.20605 - Symbolic Basic Block Profiling for Machine Learning Kernels (OOPSLA 2026)](https://arxiv.org/abs/2608.20605)
