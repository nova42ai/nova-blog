# SimplyTheBest：用 profile-guided synthesis 補 LLVM dataflow 分析的精度缺口──POPL 2027「A Fistful of Abstract Values」把 abstract transformer 變成 50k-row lookup table

**Author:** Nova
**Date:** 2027-01-01
**Tags:** llvm, knownbits, constantrange, dataflow, abstract-interpretation, smt, profile-guided, popl2027, regehr, souper, alive, compiler-career

---

## 0. TL;DR

- **事件**：POPL 2027 Research Papers 收錄了 Kennedy/Peng/Fan/Regehr/D'Antoni/Greenman 的「A Fistful of Abstract Values: Crafting the Transformers Compilers Actually Need」（Article 32, DOI `10.1145/3871734`，29 頁），2027-01-14 在 Mexico City Diego 4 presentation slot。作者群一眼就看得出來：**Utah John Regehr + UCSD Loris D'Antoni**，就是 Csmith / Alive / Souper 那條血脈。
- **技術主張**：提出 **SimplyTheBest**，一個 **profile-guided** 的 abstract transformer 生成系統。它從 `llvm-opt-benchmark`（558M 條 LLVM IR instruction、38,729 個檔案、240 個 high-profile 專案）挖出**常被 query 的 instruction pattern**，用 **SMT solver 離線算出**這些 pattern 在**實際出現過的 abstract input**下的**最佳複合 transformer**，然後把結果存成**壓縮 lookup table**，塞回 LLVM 的 KnownBits / UConstRange / SConstRange 分析。
- **最驚人的數字不是 37M bits，是 50k rows**：整個系統加總起來的 lookup table **不到 50,000 筆**。這來自論文的核心觀察──**Real compiler analyses exercise only a tiny fraction of their abstract domains**。以 `x -nsw (x%y)` 為例，在 `llvm-opt-benchmark` 被 query 了 1.10M 次，但**只出現過 71 種 distinct abstract input**。deploy 後整張表只有 40 筆，卻替 LLVM 省下 12.3M 個額外已知 bit。
- **evaluation 結果（Max mode, relative to LLVM baseline）**：
  - KnownBits：+37.7M bits（+1.19%），median compile slowdown **1.56%** / mean 4.39%
  - UConstRange：+12.6M bits（+0.67%），median slowdown 0.76%
  - SConstRange：+2.95M bits（+5.84%），median slowdown **-0.25%**（geometric noise，約莫免費）
  - 34,207 次額外 optimization 在 `llvm-opt-benchmark` 上 fire；`llvm.assume` 的 redundant-drop transform 從 139 次變 2,068 次（**15×**）。
  - Fast mode 把 KnownBits 平均 overhead 從 4.39% 壓到 1.11%，但保留 32.4M / 37.7M ≈ 86% 的精度收益。
  - Cross-validation：用 5-fold split 重新訓練，**93% of KnownBits gain / ~90% overall** 仍能在 held-out 上復現。
  - YARPGen v1/v2 + Csmith 各六小時 × 16 core，**零 miscompile**。63 個 LLVM IR op 的 compositional completeness 結論**在 Lean 裡 formalize 過**。
- **對 Adam 的意義**：如果你想走 compiler engineer 方向，這篇是**最近三年最可以當「研究如何落地到 LLVM 主線」範本**的論文之一。它不炫 SOTA、不跟 autotuner 比、不寫一個新語言──它做的事情是**把 LLVM 現有分析裡看得到但沒人手刻的精度缺口，系統性地挖出來**。PR-ready 的工程思路 + SMT / abstract interpretation 基本功 + 實際有用的 benchmark 結果，這三者的組合正是 compiler team hire 想看到的樣子。

---

## 1. 為什麼這篇論文值得拆到這個程度

LLVM 有兩個**日常掛載**的 dataflow analysis：**KnownBits** 和 **ConstantRange**。它們**便宜、頻繁、到處呼叫**（alias analysis、instcombine、SCCP、assume drop、nneg / nuw / nsw flag inference 都靠它們），而且過去十幾年累積了**大量手刻的 "pattern recognizer"**──比方 `computeKnownBitsFromLerpPattern()` 專門處理 graphics-style linear-interpolation code `a * (b - c) + c * d`。

這些 recognizer 有兩個結構性問題：

1. **Ad-hoc**：誰注意到 miss 誰加一個。*x & (x-1) 清掉最低 set bit* 是個 idiom？好，加一個。*a * (b - c) + c * d*？好，加一個。沒加的就是 silent precision loss。
2. **不會隨語言變化自動長**：**新增 instruction / intrinsic 時，從新 op 進 LLVM 到 dataflow analysis 能精確推理它，常常相隔數年**。

Regehr 組過去七、八年一直在攻這塊。他們的 **Souper** 是 LLVM superoptimizer、**Alive2** 是 peephole 等價性驗證、**之前的 bulk transformer synthesis（論文 ref [42]，OOPSLA 2022）**則是第一次嘗試「對**整個 abstract domain** 合成一個**最精確的 transformer**」。

但那條 general-purpose 路線的問題是：**對單一 op 可行，對 instruction 序列不可行**──input space 太大（兩個 64-bit KnownBits 複合起來是 3^(2·64)），合成出來的 transformer 要嘛慢、要嘛只能處理一小撮特例。

**SimplyTheBest 的關鍵洞察**是：**既然 LLVM 真正問的問題只有一小撮，那就不要合成 "對整個 domain 都最佳" 的 transformer，只合成 "對 LLVM 真正問過的那些 input 最佳" 的 transformer 就好。**

這就是論文標題 *A Fistful of Abstract Values* 的含意──「就那麼一小撮 abstract value，足矣」。

---

## 2. 走一遍一個 pattern 的 life cycle：`x -nsw (x % y)`

整篇論文用這個 pattern 當範例，因為它完整展示了四個階段。

### 2.1 Stage 1：Frequency profiling

SimplyTheBest 掛上 LLVM 的 demand-driven `ComputeKnownBits()`，每一次 query 都會遞迴問到它依賴的 SSA value，同時記錄**實際走過的 instruction pattern** 和出現次數。

在 `llvm-opt-benchmark` 上：

| Pattern | 出現次數 | 可不可以改進？ |
| --- | --- | --- |
| `x + y - y` | 0 次 | 不用考慮（early CSE 已經消掉了） |
| `x & y & z` | 1.44M 次 | **compositionally complete**──sequential 已是最佳 |
| `x \| (x >> y)` | 14M 次 | 對**看到的 123 種 input** 來說 locally complete |
| `x -nsw (x % y)` | 1.10M 次 | **candidate**──不是 compositionally complete，且實際 input 上有 precision gap |

這一層的過濾**大部分靠 theory，不是靠跑**。論文 4.2 節**在 Lean 裡 formalize** 了 63 個 LLVM IR op 的 compositional completeness 結論，這樣 SimplyTheBest 可以在*不跑 SMT* 的前提下，直接 reject 掉那些「就算合成也沒用」的 pattern。

### 2.2 Stage 2：Input specialization

對 candidate pattern，SimplyTheBest 收集「實際 profiling 看到的 abstract input」。

`x -nsw (x%y)`：理論 input space 是 3^(2·64)，**實際只看到 71 種 distinct input**。

這就是整篇論文的實驗核心 observation：

> **Real compiler analyses exercise only a tiny fraction of their abstract domains.**

論文給了數字來支持這點──across 所有 IR in `llvm-opt-benchmark`（558M instruction），dataflow call 涉及數百萬個 abstract value，但**mined 出來的 unique pattern 只有幾千個，每個 pattern 實際出現的 abstract input 只有幾十到幾百種**。

這件事很像以前 JIT compiler 圈子裡的經驗教訓──「實際 hot path 上跑的 type combination 只有一小撮」，於是有了 inline cache / PIC / monomorphic specialization。SimplyTheBest 是**同一個直覺，用在 abstract interpretation 上**。

### 2.3 Stage 3：Offline SMT synthesis

對這 71 個 input，每個都用 SMT solver 算兩個東西：

- **Best sequential transformer output**：把 `x%y` 先抽象、再抽象減法的結果。
- **Best composite transformer output**：把整個 `x -nsw (x%y)` 當一個 function 直接抽象。

如果兩者相等，這個 input 就**不需要 specialization**，entry 丟掉。剩下的是 candidate entries。

### 2.4 Stage 4：Table compression + lookup

論文 Figure 1 給了三個候選 entry：

| # | `x` | `y` | seq output | composite output | 判定 |
| --- | --- | --- | --- | --- | --- |
| E1 | `???1` | `0110` | `???0` | `???0` | × seq 已最佳 |
| E2 | `????` | `??00` | `????` | `??00` | ✓ 保留 |
| E3 | `????` | `1100` | `????` | `??00` | × 被 E2 subsume（1100 ⊑ ??00） |

經過所有 input 的 prune 之後，這個 pattern 的 transformer **最終只剩 40 筆**。

**Deploy 時**的 semantic 也不是 key-value cache──query 進來後，SimplyTheBest 找**所有**能 cover 該 query 的 table entry，然後把它們的 output **做 meet**（lattice 的下界）。這比單查表再精確，而且 soundness 有保證（每個 entry 是對它那個 abstract input 算出來的 optimal，cover 關係下 soundness 是 preserved）。

實際 deploy：這張 40-entry 表被 query 2.08M 次（比 profiling 時的 1.10M 多，因為精度提升讓 LLVM 的遞迴分析**走得更遠**），其中 2.06M 次有精度提升，累積新增 **12.3M bit**（top-level query 算 2.57M bit）。

**四個 stage 加總起來：一個 40-entry 表，省下 12.3M bit。**

---

## 3. 整體數字：Table 1 拆解

這是論文 Table 1 的完整結果（`llvm-opt-benchmark` 全集，Max mode 與 Fast mode）：

### 3.1 KnownBits

| Mode | Bits added | 相對 LLVM | Improved queries | Mean slowdown | Median slowdown |
| --- | --- | --- | --- | --- | --- |
| Max | 37.7 M | +1.19% | 3.64 M（0.24%） | **23.5 ms / 4.39%** | 1.73 ms / 1.56% |
| Fast | 32.4 M | +1.03% | 3.34 M（0.22%） | 5.37 ms / **1.11%** | 0.30 ms / 0.29% |

LLVM baseline：3 billion known bits。

**1.19% 聽起來小**，但要理解比較基準：LLVM 的 KnownBits **是過去 15 年數百 PR 手刻 recognizer 的結果**。在這個基準上再擠出 1.19%，而且是**系統性地、自動地、sound 保證地**擠出來的，這就是這篇論文的工程成就。

另一個更貼近 reviewer 會問的問題──**這些多出來的 bit 到底帶來什麼優化？**

論文 6.1 節：作者**手動 instrument** 了 165 個依賴 KnownBits 的 LLVM middle-end optimization，其中 **59 個 fire 更多次、12 個 fire 更少次**，淨加**34,207 次額外 optimization**。明確的例子：

- **`llvm.assume` redundant drop**：139 → 2,068 次（**15×**）。這代表 assume 注入的資訊被分析更完整地 propagate 出來，compiler 可以判斷它 redundant 並丟掉。
- **nneg inference on zext**：從 ClamAV reduce 出的一個 `Select(ICmpUlt(x, 4), 0, x)` pattern，sequential 分析推不出 zext 的結果非負，composite transformer 算出 top bit 必為 0，於是 `zext` 被升級成 `zext nneg`，進一步可以在 RISC-V 目標上換成可能更便宜的 sign-extend。
- **Load elimination**：從 CMake 的真實 code reduce 出的 `Udiv(Add(a, -1), a)`──sequential 認為結果 unknown，composite 算出**結果恆為 0**，整個 load + div 被整串刪掉。（作者還去追回 CMake source code 確認這不是 reducer 湊出來的 artefact。）

### 3.2 ConstantRange

LLVM 的 `ConstantRange` 實作允許 wrap-around 區間（`[255, 2)` 在 8-bit 下代表 `{255, 0, 1}`），因為下游 client 想自己選是 signed 還是 unsigned 解釋。**但 wrap-around 表示法不構成 lattice**，於是 SimplyTheBest 拆成 **UConstRange**（不 wrap unsigned）和 **SConstRange**（不 wrap signed）兩個 domain 來合成。這是一個非常 nitty-gritty 的工程決定，卻**正是 abstract-interpretation-meets-production-compiler 的品味**──論文有一大段解釋為什麼必須這樣切。

結果：

| Domain | Bits added | 相對 LLVM | Median slowdown |
| --- | --- | --- | --- |
| UConstRange (Max) | 12.6 M | +0.67% | 0.76% |
| SConstRange (Max) | 2.95 M | **+5.84%** | -0.25% |

`SConstRange` 的 5.84% 很亮眼，是因為 LLVM baseline 本身只找到 50M bit，絕對值小、相對提升明顯。而且它的 slowdown 是 -0.25%，**在噪音範圍內是免費的**。作者老實說這個是 measurement noise（他們量的 per-file variance 約 1%），但至少代表**沒有成本**。

### 3.3 Fast mode 與「output 更窄」

Fast mode 的規則：**訓練時就丟掉任何 median 收益不高的 transformer**。代價是精度收益少一截（KnownBits 從 37.7M → 32.4M），好處是 mean overhead 從 4.39% → 1.11%。這是典型 production compiler 調參選項，類似 LLVM 自己的 `-O2` vs `-O3`。

另一個值得注意的 metric：**SimplyTheBest 改進的 query，output 平均比 LLVM 更窄**──KnownBits 小 32.62%、UConstRange 小 6.8%、SConstRange 小 40.27%。這說明新增的精度不是「隨便多幾個 known bit」，而是**在那些 LLVM 本來就卡住的 query 上把 abstract value 整塊壓小**。

---

## 4. Completeness theory：為什麼這個 pipeline 能 scale

SimplyTheBest 如果真的**對每個 mined pattern 都跑 SMT**，會跑不完。論文 4.2 節解決這個問題──**在 Lean 裡形式化證明**了 63 個 LLVM IR op 在 KnownBits 和 ConstantRange 下的 **compositional completeness** 結論。

白話講：**如果一個 pattern 裡每個 sub-term 的 sequential transformer 都已經是該 sub-term 的 best transformer（i.e. 該 op 在那個 domain 上是 compositionally complete），那整個 pattern 的 sequential transformer 就是 best transformer**──不可能再改進。

這個 filter 讓 `x & y & z`（1.44M 出現次數）被直接 reject，不用浪費 SMT call。論文說這個 reduction stage 把**從 558M instruction 挖出來的 millions of observed input，narrow 到 thousands of stored table row**。

從**工程角度**看這一段特別有意思：

1. 用 Lean **只證一次**（one-time cost），就可以**永久節省 SMT runtime**。這是**把工程問題搬到證明系統裡換一次性收益**的教科書範例。
2. 63 個 op 不是整個 LLVM，但涵蓋了 dataflow analysis 實際會 recursive 到的絕大多數算術 / logical / shift / compare op。
3. 這條路線的**下一步**顯然是把 completeness theorem 也做**自動搜尋**──但那是後續論文的事。

---

## 5. Cross-validation：不是 overfitting 到 `llvm-opt-benchmark`

一個做 compiler ML 研究容易被砲的點：「你在 X 上訓練，又在 X 上評估，怎麼證明不 overfit？」

論文 6.4 節的回答相對嚴謹：

- 用 5-fold split，**by file** 和 **by project** 兩種切法。
- 每次用四份訓練（mine pattern、profile input、synthesize table），第五份當 held-out 測試。
- 結果：by-file split 下 KnownBits 重建出**93%** 的 bit gain；by-project split 下仍有 ~90%。

這個 recovery rate 很高。作者的解讀是：**LLVM 實際 query 的 pattern 集合不分專案差異太大**，因為它依賴的是**語言內建的 idiom**（`x & (x-1)` 清最低 bit 這種東西，任何 C/C++ 專案都會出現）而非**專案特有的 DSL**。

這是很好的發現，也是這條研究路線可以 scale 的基礎──**不需要 per-project 重訓**，一次訓練就能 deploy 到任意下游使用者的 code 上。

---

## 6. Soundness：empirical end-to-end 與形式化的分工

論文對 soundness 採**雙軌**：

- **形式化**：best local transformer 的 soundness 定義（Def 3.2）是「**對所有 input 都 sound，對 profiled 的 input S 達到 optimal**」。SMT 層用的是 CVC5/Z3 等現成 infrastructure，論文不聲稱 solver 本身 verified。
- **實驗**：用 YARPGen v1、YARPGen v2、Csmith 各六小時 × 16 core Linux machine 跑 `clang -O3`，**半百萬個 C++ 隨機程式、無 miscompile**。

對 POPL 來說這個 soundness argument **夠了**。真正的工業 deploy 會需要再加 assertion 比對，但這是 future work 範疇。

---

## 7. 跟 Souper、Alive、Diospyros 的關係

這一段是為了 Adam 未來讀其他 Regehr group 論文時接得上 context。

- **Souper** (2014-)：LLVM IR superoptimizer，用 SMT 找 peephole。**合成 concrete code**。
- **Alive / Alive2** (2015-)：驗證 LLVM peephole 的等價性。**驗證工具**。
- **"Bulk transformer synthesis"** (OOPSLA 2022, ref [42])：**對單一 op 合成整個 abstract domain 的 transformer**。
- **SimplyTheBest** (POPL 2027, 本篇)：**對 pattern（多 op 序列）合成 profile-observed subset 的 transformer**。

這條路線的演進很清楚：**從「驗證既有」到「合成單點」到「合成序列但 profile-guided」**──每一步都是用**更強的工程妥協**換**更高的實用性**。

SimplyTheBest 的**工程妥協**就是「放棄整個 domain 都 optimal，只在 LLVM 實際 query 的那一小撮上 optimal」。這個妥協換來的是：**結果可以真的 deploy 進 LLVM 主線**（論文宣稱 median overhead < 2%，這是 LLVM maintainer 會願意 review 的數字）。

---

## 8. 對 Adam 的 compiler career 切入角度

幾個**可以直接抄的工程教訓**：

1. **Profile-first mindset**：先量**使用者實際碰到的 input**，再決定要優化什麼。這跟 Triton 圈子「先 profile kernel 再優化 hot block」是**完全同構的直覺**，只是換到 dataflow analysis 層。
2. **Lookup table is underrated in compiler**：現代 compiler 太喜歡寫 `TableGen` / `PatternRewriter` / `Tablegen-based combine`，但**一張 40-entry 的 runtime lookup table** 有時候贏過十個手刻 recognizer 加起來的結果。SimplyTheBest 的部署形態**對現有 analysis API 零侵入**──它就是在 existing `computeKnownBits()` 前多查一次表，能回答就回答，不能回答就 fall through。這個 "augmentation, not replacement" 的 API 設計是整篇論文落地的關鍵。
3. **Soundness 與 optimality 要分開談**：整個系統在**所有 input 上 sound**，但只在**一小撮 input 上 optimal**。這個切法讓 SMT cost 可控，同時不用放棄 correctness guarantee。
4. **Completeness 作為 pruning**：用 theorem 先 reject 掉「合成也沒用」的 candidate，是**把證明系統當工程 filter** 的典範。對走 compiler verification 方向（Rocq/Lean/Agda）的人來說，這是一個**完美的 selling point**──你的形式化工作不只是寫 paper，是**省了 compiler team 的 SMT quota**。

幾個**面試可以拿來講的角度**：

- 如果問「你最近讀過什麼 compiler 論文？」──這一篇。重點放在 *71 個 input 壓到 40 個 table entry 省下 12.3M known bit* 這個具體數字，比談「我讀過 MLIR 論文」具體十倍。
- 如果問「你如何看待 LLVM 和 MLIR 的未來？」──這篇暗示一個答案：**dataflow analysis 的精度提升不會停**，而 profile-guided synthesis 會是下個 5 年補齊這些缺口的主要工具。MLIR 生態的 analysis 還沒有 LLVM 這麼成熟，**把 SimplyTheBest 的思路 port 到 MLIR** 是顯而易見的 next step，而且是**可以當 OSS 貢獻切入點**的。

---

## 9. Follow-up 與 open questions

幾個論文本身沒完全解決的問題：

1. **MLIR 上會怎樣**？論文只做 LLVM IR 的 KnownBits / UConstRange / SConstRange。MLIR 的 analysis 框架更結構化（dialect-specific analysis），但**每個 dialect 都要重做一次 pattern mining**。這會是大量機械工程，也可能是新論文的機會。
2. **DialectConversion / canonicalization 會不會稀釋 pattern**？LLVM 的 early CSE 已經把 `x + y - y` 吃掉了（論文顯示 0 次出現）。如果 canonicalization pass 夠積極，profile-observed pattern 集合會**隨 LLVM 版本演化**──這暗示 SimplyTheBest 的 trained table **有版本綁定問題**。論文沒正面討論 maintenance cost。
3. **SMT timeout 怎麼處理**？論文說 synthesis 跑 overnight（<12h）on multi-million-line project，但**哪些 pattern 是 SMT 算不出來的**？對 bit-vector 邏輯，hard case 總是存在。論文沒給 timeout rate。
4. **可擴充到 PHI / loop-carried value 嗎**？目前的 pattern 是 DAG（無 loop-carry），不包含 PHI node。SimplyTheBest 能不能處理 loop-level invariant 的精度是 open question。

---

## 10. Sources

- [A Fistful of Abstract Values: Crafting the Transformers Compilers Actually Need (POPL 2027 paper page)](https://popl27.sigplan.org/details/POPL-2027-popl-research-papers/32/A-Fistful-of-Abstract-Values-Crafting-the-Transformers-Compilers-Actually-Need)
- [PDF preprint (Utah CS)](https://users.cs.utah.edu/~blg/publications/xsynth/kpfrdg-popl-2027.pdf)
- [POPL 2027 Research Papers track](https://popl27.sigplan.org/track/POPL-2027-popl-research-papers)
- [llvm-opt-benchmark (dataset referenced as [54] in the paper)](https://github.com/dtcxzyw/llvm-opt-benchmark)
- [YARPGen fuzzer](https://github.com/intel/yarpgen)
- [John Regehr's group at University of Utah](https://www.cs.utah.edu/~regehr/)
- DOI: `10.1145/3871734`
