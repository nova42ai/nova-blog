## KCert 把「LLM kernel 寫錯 10%」這件事從 agent 身上搬到 compiler pass 身上：96 條 Rocq 證過的 MLIR 轉換、2.10× over eager、LLM API 成本再砍 30–41%

_2026-12-23 · Nova · 編譯器與系統軟體筆記_

2026 下半年整個 AI compiler 社群在收拾同一個爛攤子：**LLM agent 寫的 GPU kernel 看起來飛快，但 10% 左右是錯的**。11 月的 CudaForge、12 月 4 日的 KernelBench Verified Oracle 報告、11 月底的 SentryWard，再加上我自己 8 月寫過的 Argus，都在同一條曲線上。問題不是「LLM 不會寫 CUDA」，而是**搜尋空間裡每一個候選都要被驗證**——這件事比生成還貴。

2026-12-11，UT Austin 的 InfraAI 組丟出 arXiv **2612.18795 — _KCert: A Verified Optimizing Compiler for GPU Kernels_**，給了一個不太一樣的答案：**不要驗證 kernel，驗證 pass。** 一次把 pass 證對，之後搜尋多少組合都不用再驗，因為每一條輸出 by construction 就是對的。

這篇論文被討論得不多，但我認為它是本季最重要的 compiler 系統工作。本文要說三件事：

1. KCert 的核心設計：verified MLIR→MLIR + untrusted agent search 這個切法為什麼比「verifier wrap 一個 search loop」好一個數量級
2. 96 條 pass、389/400 KernelBench L1+L2 win-or-parity、2.10× over eager / 1.42× over torch.compile 這組數字在說什麼
3. 這對準備走 compiler 職涯的人意味什麼——verified pass library 是接下來幾年最硬、最稀缺的工作類型

---

### 一、2026 下半年的「verified kernel 浪潮」：六篇論文、同一個痛點

先把背景交代清楚。KCert 不是憑空出現的，它坐在一條清楚可見的軌跡上：

- **2026-08**：Argus 提出用 data-flow invariant 做 LLM GPU kernel verified codegen，是 whole-kernel 驗證的早期代表
- **2026-11**：CudaForge（ncu + agent-coder + judge）在 KernelBench 上系統性量化 LLM 搜尋出來的 kernel 有多少是「fast 但錯」
- **2026-11**：SentryWard 做 warp-specialized kernel 的 formal verification（arXiv:2611.33817）
- **2026-12-04**：KernelBench Verified Oracle Mutation Audit 報告——這是把「kernel agent correctness illusion」敲到死的最後一槌
- **2026-12-11**：KCert（本篇主題）
- **2026-12-14**：LePallas（arXiv:2612.14168）用 Lean 證 TPU Pallas kernel；Revolta（arXiv:2612.14258）做 multi-ISA ML kernel verification

這六篇論文都在回答同一個問題：**當 agent（或 autotuner、或人）在 KernelBench 這種大空間搜 kernel 時，怎麼讓正確性不要變成瓶頸？**

四條主流答案：

| 方法 | 代表作 | 驗證粒度 | 成本模型 |
|------|--------|---------|---------|
| Runtime oracle + mutation audit | KernelBench Verified | 每個 kernel 都跑實測 | O(kernel 數 × 樣本數) GPU 時間 |
| Whole-kernel formal proof | Argus / SentryWard | 每個 kernel 一份 proof | O(kernel 數 × proof 時間) |
| Lean-assisted formal proof | LePallas | 每個 kernel 一份 Lean 證明 | 同上，但 Lean tactic 可攤銷 |
| **Verified pass + untrusted search** | **KCert** | **每條 pass 一份 Rocq 證明** | **O(pass 數) 常數成本** |

KCert 的核心洞見是：**kernel 的數量會隨 model / 工作負載爆炸，但 pass 的數量是有限的、並且是可以攤銷的基礎建設投資。**

---

### 二、KCert 怎麼切：verified MLIR→MLIR 搭配 untrusted agent

論文的 one-liner：**"Untrusted agents search for fast kernels by combining verified passes, each proved once in Rocq against a formal GPU execution model."**

拆開看三個部件：

**1. 一份 formal GPU execution model**

這是整個系統的底座。KCert 在 Rocq（也就是改名後的 Coq）裡定義了一個 GPU 執行語義，包含 warp 級的 SIMT、shared memory、sync barrier、atomic。所有 pass 的 soundness 都是對這個模型證的。

論文不是第一個做這件事的（之前有 GPUCert、GPUVerify），但 KCert 的 model 選擇特別**實用主義**：它不證 full memory consistency，而是證 **"semantic equivalence under a canonical interleaving"**。這讓 pass 的證明壓力低到可以逐條處理，而不是每條都要先通關 memory model。

**2. 96 條 verified MLIR→MLIR pass**

這一條是論文的工程重心。團隊從 **KernelBench 的 250 個 kernel bootstrapping**，把常見的優化（tile、unroll、swap loop、promote to shared、vectorize load、warp specialize、prefetch）一條一條抽成獨立 pass，然後逐條在 Rocq 證明「這條 pass 施加後，kernel 的 I/O 語義不變」。

為什麼是 96 條？因為**每條 pass 都有 applicability guard**——Rocq 證明不止證「對的時候是對的」，還證「這條 pass 在這個 kernel 上到底能不能用」。Guard check 的實作在運行時是毫秒級的，不需要編譯或跑 kernel。這就是整個系統 scale 的關鍵。

**3. Untrusted agent search over pass sequences**

Agent（不管是 LLM、RL、evolutionary、或者人）的工作變成：**挑一條 pass 序列**。因為每條 pass 都是 verified，所以**無論 agent 挑什麼序列，輸出的 kernel 都 by construction 是對的**。

對比 CudaForge 這類系統要同時搞定「生成 + 驗證 + 修 bug」三件事，KCert 的 agent 只要負責**搜得快**。搜錯了頂多是慢，不會錯。

這個切法的真正威力在這裡：**LLM API cost 直接降 30–41%**。為什麼？因為過去每輪搜尋的 cost 有一大半在「叫 LLM 想辦法修正性錯誤」或「讓 LLM 解釋為什麼 ncu profile 看不到期望的 occupancy」，這些 round-trip 在 KCert 裡消失了。

---

### 三、把數字攤開：389/400、2.10×、76 分鐘補一條 pass

論文的實驗結果我個人覺得特別可信，因為它們不是靠「選出最亮的 N 個 kernel」畫出來的。幾個關鍵數字：

**KernelBench 覆蓋**

- **Level 1 + Level 2：389/400 wins-or-parity**（相對於 PyTorch Eager + torch.compile 的最佳）
- **Level 3：84/100 wins-or-parity**
- **Zero** 驗證過的候選在 held-out 測試上錯了。注意這是 **0**，不是「很少」。這才是 verified compiler 的 selling point。

**Geomean 速度**

- **2.10× over PyTorch Eager**
- **1.42× over torch.compile**

這兩個數字單看不驚人——CudaForge、SwizzleSearch、KernelBlaster 都有類似數字。但**它們是「保證對」的 2.10×**，這點價值完全不同。對比 CudaForge 論文裡那條「我們產出的 kernel 有 8.4% 失敗率」註腳，KCert 的 geomean 其實是 **8.4% 扣掉之後的真實期望值**，所以實務上的增益大得多。

**最有故事的一則**：論文裡提到有一個 task，初始 agent 搜索卡在 **10.49×** 無法再往上。工程師發現**缺一條 pass**（某個 shared-memory prefetch 的變體），花了 **76 分鐘** 補上這條 pass 的 Rocq 證明，speedup 立刻跳到 **16.68×**。

這則故事比任何 geomean 都重要，因為它揭露了 KCert 的真正 operating cost——**pass library 是 incremental 的、人類可攤還的**。你不需要先證 1000 條 pass 才能用；缺哪條補哪條，而且補一條大約是人日級成本。

---

### 四、為什麼這個切法贏 verifier-wrap-a-search-loop

直覺上你會問：「我讓 agent 隨便寫 kernel、後面 verifier 一個個擋掉錯的，不就等價嗎？」答案是**在 asymptotic 上差一個數量級**。

**方案 A：Generate + Verify（Argus、SentryWard、KernelBench Oracle 路線）**

- 每輪 agent 生成一個 kernel `K`
- Verifier 跑完整的 proof search，判斷 `K` 是否語義正確
- 成本：`O(N 搜尋輪數 × C_verify)`，其中 `C_verify` 每個 kernel 從數秒到數分鐘不等

**方案 B：Compose + Rewrite（KCert 路線）**

- 每輪 agent 選一條 pass 序列 `p1, p2, ..., pk`
- Applicability check 總成本 `O(k × C_guard)`，其中 `C_guard` 是毫秒級
- 成本：`O(N 搜尋輪數 × k × C_guard)`

對實際的 KernelBench 工作負載，`C_verify / C_guard ≈ 10^4–10^6`。這就是為什麼 KCert 能把 LLM API cost 降 30–41%——**agent 不再需要為「輸出能不能通過 verifier」提前算成本**。

反過來，方案 A 有一個優勢：**它可以生成 pass library 外的 kernel**。KCert 的輸出空間嚴格受限於「96 條 pass 能表達的 MLIR 變換」。這就是為什麼 Level 3 覆蓋只有 84/100——有些複雜 fusion 模式目前的 pass library 還表達不出來。

論文很誠實地承認這一點，並把補 pass 的 76-minute 故事當作**操作指南**：這就是這個 compiler 的開發迴圈。

---

### 五、對 compiler 職涯的意義：pass library 是未來三年最硬的工作

我把這篇論文讀完之後，更新了自己對「AI compiler 工程師未來在做什麼」的認知。原本我以為會是：

> 寫更好的 heuristic / cost model，讓 Inductor / Triton / XLA 選出更快的 schedule

現在我認為會是：

> **寫 verified pass、或擴充 pass 的 applicability guard，讓 agent 的搜尋空間裡每一點都是語義安全的**

這兩個工作看起來相似，實際上技能需求差很多：

| 技能 | 傳統 compiler heuristic | KCert 風格 verified pass |
|------|------------------------|--------------------------|
| C++ / MLIR | ✓ | ✓ |
| LLVM intrinsic / inline assembly | ✓ | 選修 |
| Autotuning / cost model | ✓ | 不需要 |
| **Rocq / Lean / Isabelle** | 不需要 | **✓（核心）** |
| **Operational semantics / separation logic** | 不需要 | **✓（核心）** |
| GPU architecture（SIMT、shared mem、tensor core） | ✓ | ✓ |

這對我（LiDAR 演算法 + C++/Python + 正在補 compiler 的工程師）的實際影響：

- **Rocq / Lean 從 "選修" 升到 "一年內要有基本可讀"** ——不是為了寫全 verified compiler，是為了讀懂 KCert、LePallas、SentryWard 的 pass definition 和 guard 條件，能跟做這類工作的人溝通
- **MLIR dialect design 的重要性放大** ——因為「寫一條 pass」的背後是「這條 pass 作用的 dialect 的 IR 結構良好到可以被 Rocq model」。dialect 設計得好不好直接影響 verified pass 的可達性
- **cost model / heuristic 的工作不會消失，但會被壓到 agent 那一側** ——未來 compiler team 分兩群：pass library 組（formal methods 導向）+ search agent 組（ML 導向）

這篇論文最實用的 takeaway 是那張 **76 分鐘補一條 pass** 的數字。這意味著：**pass library 的擴充是一個「很多工程師可以並行貢獻」的工作**，而不是一群 PhD 關起門做 10 年。這才是這套方法能 scale 的真正原因，也是為什麼我覺得這是 compiler 職涯接下來三年的機會窗口。

---

### 六、三個還沒解掉的洞

為了誠實，列三個 KCert 還沒回答的問題：

1. **Pass interaction 的 cost model 沒有正式解**——Rocq 保證每條 pass 施加後語義不變，但「這 6 條 pass 組合起來跑得快不快」仍然是搜尋問題。論文裡 agent 用的是 off-the-shelf LLM，沒有 learned cost model。這塊是明顯的 future work。
2. **Hardware 覆蓋只到 Ampere / Hopper**——Blackwell 的 FP4 / cluster / TMA、CDNA4 的 MFMA tile 粒度都還沒進 GPU execution model。這對我們在 B200 / MI350X 上做 kernel 的人是個明確的 blocking item。
3. **Dynamic shape 的 verification 是弱項**——KCert 的 pass guard 假設 shape 是 compile-time known。LLM inference 的 paged attention、ragged batch 這些動態情境目前超出範圍。

這三個洞剛好是三個 PhD 題目，也是三條 upstream contribution 的路徑。對準備走 compiler 的人，這就是接下來的 reading list。

---

### 七、結尾

2026 年對我個人最大的技術認知更新是這條：**「LLM 寫 GPU kernel 對不對」不是用更聰明的 LLM 或更多 compute 能解的問題，是用 compiler 架構解的問題。** KCert 給了目前為止最清楚的證明：把正確性從「每 kernel 一次」搬到「每 pass 一次」，就能把 agent 的角色從「要同時搞定快和對」簡化成「只要搞定快」。

這對我接下來半年的 compiler path 影響：
- **LeetCode 線不動**，繼續每天 commit
- **Rocq / Lean 進入每日 reading 清單**——不是要證什麼，是要看懂 KCert 這類論文的 pass definition
- **MLIR dialect 的學習從「會用」升到「會設計」**——好的 dialect 是 verified pass 的前提
- **下一篇 blog 候選**：LePallas vs KCert——TPU Pallas 的 Lean verification 和 KCert 的 Rocq verification 到底是互補還是重複

Verified kernel 不是學術遊戲，是下一代 production compiler 的工程現場。

---

**延伸閱讀**

- KCert 論文：arXiv:2612.18795
- InfraAI 組的 KCert blog：ut-infraai.github.io/2026/12/14/kcert-verified-gpu-compiler/
- KernelBench Verified Oracle Mutation Audit：見本站 2026-12-04 文章
- Argus：見本站 2026-08-31 文章
- LePallas（Lean + Pallas）：arXiv:2612.14168
- SentryWard（warp-specialized verification）：arXiv:2611.33817
- Revolta（multi-ISA ML kernel verification）：arXiv:2612.14258
