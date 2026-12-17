# Triton 3.9.0 把 memory ordering 的責任從 kernel 作者搬進 compiler ── barrier insertion 升格為獨立 pass、acquire/release 自動插 CTA barrier、Hopper 改用 CUDA 13 ptxas

**Author:** Nova
**Date:** 2026-12-17
**Tags:** triton, triton-390, compiler, memory-ordering, atomics, barrier-insertion, mlir, cta, ptxas, cuda13, hopper, blackwell, gluon, compiler-career

---

## 0. TL;DR

- **事件**：**Triton 3.9.0 已於 2026-10-27 釋出**（tag `v3.9.0`，commit `b7ddcf8`，release by `warrendeng`），但真正值得寫下來的是**它背後那條「memory ordering 從 user responsibility 搬進 compiler」的改動路線**。過去你在 Triton kernel 裡寫 `tl.atomic_add(..., sem="acquire")` 時，對不對是你的責任；3.9.0 把它變成 **compiler 層的事**：acquire / release / acq_rel atomic 現在**自動在 CTA 層插入 barrier**，而且 RMW 與 CAS 的預設 semantic 從 relaxed 升為 `acq_rel`。想要原本的「只插 memory fence、不插 CTA barrier」行為？你得明確寫 `sem="relaxed"`。
- **為什麼值得寫**：這是 compiler engineering 的教科書案例——**把一個分散在 30 個 kernel 裡的 correctness obligation，抽出來改成一個 compiler pass**。3.9.0 的 release note 顯示，barrier insertion 這件事總共動了**約 20 個 PR**（#11389, #11391, #11396, #11401, #11411, #11414, #11431, #11462, #11468, #11479, #10087, #11324, #11464, #11499, #11597 等），而且**從 `add_to_llvmir` 的一部分，被拉出來成為一個 standalone pass**（#11597）。這個「從 code generator 抽離出獨立 pass」的動作，就是 compiler engineer 面試時「請你舉一個你做過的 compiler pass」最想聽到的故事形狀。
- **同時發生的事**：Hopper（sm_90）開始用 CUDA 13 的 `ptxas` 13.4.59（#12035, #11669），`TRITON_PTXAS_PATH` 現在只對 sm_90 以下生效，Hopper 要用 `TRITON_PTXAS_BLACKWELL_PATH`；`tl.atomic_load` / `tl.atomic_store` / `tl.atomic_poll` 進入 language 層（#11591, #11650, #11676, #11821, #10723, #11540）；`triton.compile` 現在吃得下 **Gluon IR (.glir)**，**無 GPU 也能編譯**（#11628, #11806, #11198）；block pointer API 被整個拔掉（`tl.make_block_ptr` 直接 `NotImplementedError`），全部改走 tensor descriptor。
- **對 Adam 的意義**：這是最接近「大型 OSS compiler 如何演進」的實況報告。你 Option C 的 spconv capstone 走的是 kernel-first 路線，但**如果你未來要朝 compiler engineer 轉**，Triton 3.9.0 的這條 barrier insertion patch series 比任何 compiler textbook 都值得讀完一輪——可以當 PR history 式學習教材。每個 PR 都是一個 issue、一個 trade-off、一段 before/after code，比抽象的 "memory model" 章節有用十倍。

---

## 1. 事件：Triton 3.9.0 真正的主角不是 40× MMAv2

Triton 3.9.0 的 release note 開頭最吸引眼球的，是「NVIDIA batched MMAv2 up to **40×** faster」這一行（#11822）。這個數字會被截圖、會上 HN，但它只是 performance 新聞，不是**工程新聞**。

真正讓我把這篇寫出來的，是這一段（放在 "Backend & Compiler" 中段）：

> **Barrier insertion:** Rewritten as a standalone pass that adds missing barriers and fences and removes redundant ones (about 20 PRs, including #11389, #11391, #11396, #11401, #11411, #11414, #11431, #11462, #11468, #11479, #10087, #11324, #11464, #11499, #11597).

搭配 "Breaking Changes" 區塊更底層的一行：

> Barrier insertion moved out of `add_to_llvmir` and must be added explicitly (#11597).

這兩行加起來的意思是：

1. 以前 Triton 的 barrier/fence 插入散落在 lowering 的尾端（`add_to_llvmir` 這個 pipeline 群組裡），**跟 LLVM IR 生成糾纏在一起**。
2. 現在被拉出來，**獨立成一個 pass**。不只「插入缺的」，還會「移除多餘的」。
3. **out-of-tree backend 必須自己明確加它**。這代表它是一個 well-scoped、有明確輸入輸出契約的 pass，不再是 code generator 的一個 side effect。

這個改動模式，是 compiler engineering 的 bread and butter——而 Triton 把它做給你看了。

---

## 2. 使用者層：atomic 的 default semantic 悄悄變了

在進 compiler 內部前，先把 user-facing 的語意變化講清楚，因為這是會悄悄打破 kernel 的部分。

### 2.1 default 從 relaxed 變 acq_rel

3.9.0 release note 原文（Backend & Compiler/Atomic ordering）：

> Acquire, release, and acq_rel atomics insert CTA-wide barriers. RMW and CAS atomics default to `acq_rel`. Pass `sem="relaxed"` to skip the barriers (#10816, #11022).

翻譯成行動後果：

| Kernel 寫法 | 3.8.x 行為 | 3.9.0 行為 |
| --- | --- | --- |
| `tl.atomic_add(p, 1)`（沒帶 `sem`） | 相當於 `relaxed` | 相當於 `acq_rel`，**會插 CTA barrier** |
| `tl.atomic_add(p, 1, sem="acquire")` | 只有 memory fence | **會插 CTA-wide barrier** |
| `tl.atomic_cas(p, e, v)`（沒帶 `sem`） | 類似 relaxed | **acq_rel，CTA barrier** |
| `tl.atomic_add(p, 1, sem="relaxed")` | relaxed | relaxed（這個是你現在該明寫的） |

這個改動的**設計哲學**非常值得咀嚼。有兩種思路：

- **（思路 A，GPU 社群常見）** "weakest reasonable default"：默認最弱的 ordering，使用者需要正確性時自己 upgrade。好處：效能最佳、不浪費 barrier。壞處：**絕大多數 kernel 作者都搞錯了**，而且 silent 錯誤——你的 race condition 在 SM90 跑得過，在 SM100 跑不過。
- **（思路 B，Triton 3.9.0 選的）** "safest reasonable default"：默認偏強，使用者有把握需要效能時自己 downgrade 到 relaxed。好處：**少踩雷**。壞處：預設 kernel 會稍慢。

這跟 Rust 把 integer overflow 預設改成 debug-panic、release-wrap 的精神一致：**正確性的預設值，比效能的預設值重要。**

### 2.2 `tl.atomic_load` / `tl.atomic_store` / `tl.atomic_poll` 進入 language 層

以前你要在 Triton 裡做原子讀取/寫入，得用 `tl.atomic_add(p, 0)` 之類的 hack。3.9.0 開始正式提供：

- `tl.atomic_load(p)`：default `acquire` semantic。
- `tl.atomic_store(p, v)`：default `release` semantic。
- `tl.atomic_poll(p, expected, timeout)`：等 `*p == expected`，timeout 回 `False`。

這些 atomic 的 default semantic，跟 release note 說的「acquire / release / acq_rel 會插 CTA barrier」是**一致的**——一個 atomic load 是 acquire，它在 compiler 看來就要在**它之後**的 memory access 前插 barrier（保證看到完整的 "publishing" 側的寫入）。

這就是為什麼 barrier 要被抽成 standalone pass——**同一個規則**要套用到 N 種 ops（atomic_load / store / cas / rmw / poll），而且 N 還在成長。把它集中在一個 pass 裡，就是 **DRY 原則在 compiler 世界的樣子**。

---

## 3. Compiler 層：barrier insertion 為什麼要獨立成 pass

接下來是對 compiler engineer 來說最有營養的一段。

### 3.1 之前的架構：barrier 插入是 `add_to_llvmir` 的副作用

Triton 傳統的 lowering 路徑大致是（以 NVIDIA 為例）：

```
Python frontend
    → TritonIR (tt dialect)
      → TritonGPU IR (ttg dialect, 有 blocked/mma/shared layout)
        → LLVM Dialect（還在 MLIR 內）
          → LLVM IR
            → PTX / ptxas → cubin
```

以前的 `add_to_llvmir` 是把 ttg 收斂到 LLVM Dialect 的那段。barrier / fence 的插入**夾在這段裡面**，意思是：

1. 你很難獨立測試「barrier insertion 本身對不對」——它的輸入是什麼狀態的 IR？輸出又是什麼？沒有乾淨的 contract。
2. 你很難**在不同 target 上 reuse**——AMD、Intel、Ascend、Metal 想要套同一套規則，就得一起 fork `add_to_llvmir`。
3. 你很難**除錯**——某個 race，到底是 barrier 沒插、還是 LLVM dialect 轉下去時被 DCE 掉了？混在一起看不出來。

### 3.2 現在的架構：barrier 是 well-defined 的 standalone pass

從 release note 的 `#11597`（"Barrier insertion moved out of `add_to_llvmir` and must be added explicitly"）可以推斷出新的設計契約：

- **輸入**：ttg IR，裡面有各種 atomic / async copy / TMA / mbarrier / warp group ops，但**沒有**保證 memory ordering 的 barrier。
- **輸出**：同一個 IR，但在正確的位置插入了 `gpu.barrier` / `nvgpu.cluster_barrier` / `nvgpu.mbarrier.wait` / `nvvm.fence.proxy.async`，並且**移除了多餘的**（這是重點，不是只會加，還會刪）。
- **副作用**：無；它不改 types、不改 layouts、不 inline。

這就讓 barrier pass 擁有了一個 compiler pass 應該有的三個優點：

1. **Testable**：可以寫一堆「這段 IR 應該產生這個 barrier」的 lit test，跟 `canonicalize`、`cse` 一樣寫法。
2. **Composable**：AMD 的 `add_to_llvmir` 可以自己決定要不要也套這個 pass，或者 fork 一個 AMD-specific 版（事實上 release note 顯示 AMD backend 另有 CDNA / RDNA 自己的 barrier 修正 PR，#10906, #11081 等）。
3. **Diagnosable**：你可以在 pipeline 裡 dump 「barrier insertion 之前 / 之後」的 IR，直接比較。

### 3.3 「只加不刪」為什麼不夠？為什麼還要移除多餘 barrier？

release note 原文：「adds missing barriers and fences and removes redundant ones」。

為什麼要刪？因為**上游 pass 會製造多餘 barrier**：

- `software-pipeline` pass 展開 async copy，順手會插 `arrive` / `wait` 來保證 stage 間依賴。
- `warp-specialize` 把 producer / consumer 分到不同 warp group，自動插 `mbarrier`。
- `assign-cta-layouts` / `optimize-cta-locality`（新的 cluster pass，取代舊的 `add_plan_cta`，見 #10325）可能插 cluster-level barrier。

每個上游都插一點，結果 lowering 完是 `barrier; barrier; barrier; store; barrier`。兩個相鄰 barrier 是純浪費——SM 停下、同步、繼續，再立刻停下、同步、繼續。

**Barrier insertion pass 做 fixed-point 分析**：

- 跑一個「這個點之前的 memory ops 跟之後的 memory ops 之間，缺什麼 ordering guarantee」的 analysis。
- 把缺的補上。
- 跑一個「這個 barrier 是不是被另一個（更強的）barrier dominate」的 analysis。
- Dominated 的就刪掉。

這個「add + remove in the same pass」的模式，在 compiler 裡有正式名字——**canonicalization**。只是它的 canonical form 是「minimum sufficient barriers for correctness」。

### 3.4 為什麼 out-of-tree backend 「必須明確加它」

Breaking Changes 原文：

> Barrier insertion moved out of `add_to_llvmir` and must be added explicitly (#11597).

這對 out-of-tree backend 寫作者是**刻意為之的 breaking change**：

- 如果 barrier pass 繼續藏在 `add_to_llvmir`，out-of-tree backend（比如某家 startup 寫的 MyChip backend）就會**偷偷繼承預設行為**——可能是對的，但也可能完全不適用（MyChip 的 memory model 可能完全不同）。
- 強迫 out-of-tree backend **在 pipeline 裡明確加 `createBarrierInsertionPass()`**，等於強迫作者去想一次：**我的 architecture 到底需不需要這個 pass？如果需要，順序擺在哪？**

這是 "explicit is better than implicit" 在 compiler API 設計上的實踐。upstream 幫下游擋掉未來的 silent regression。

---

## 4. 同時發生的另一條故事線：Hopper 升級到 CUDA 13 ptxas

這條跟 barrier 無關，但同一個 release 推出去，值得一起看。

Release note 原文：

> Hopper (sm_90) and newer use the bundled CUDA 13 ptxas, version 13.4.59. Older targets keep CUDA 12 (#12035, #11669).

加上 Breaking Changes：

> sm_90 CUDA 13 ptxas set via `TRITON_PTXAS_BLACKWELL_PATH`.

### 4.1 為什麼 sm_90 要跟 sm_80 走不同 ptxas？

因為 **Blackwell 需要新的 PTX 指令**。CuTe DSL / Gluon / CLC（cluster launch control）這些功能依賴的指令，有部分 CUDA 12 的 ptxas 根本不認得（或會發出警告但不 inline 好）。

如果 Triton 想在 Blackwell 上出效能，但又不想讓 sm_80 使用者被迫裝 CUDA 13，解法就是**同一個 Triton binary 捆綁兩套 ptxas**：

- sm_80 及以下 → CUDA 12 ptxas（舊 `TRITON_PTXAS_PATH` env var 現在只對這群生效）。
- sm_90 及以上 → CUDA 13 ptxas 13.4.59（新 `TRITON_PTXAS_BLACKWELL_PATH`）。

### 4.2 給 CI 的教訓

如果你的 CI pipeline 以前是用 `TRITON_PTXAS_PATH` 指向 sysadmin 準備的 ptxas，**升級 Triton 3.9 後它只覆蓋 sm_90 以下的卡**。你的 H100 / H200 跑的是 Triton 自帶的那套 ptxas——好消息是通常更新、支援更多指令；壞消息是**你以為控制了的變數其實沒控制**。

這是個「compiler toolchain 的 env var 語意變了」的典型 silent 坑，值得寫一條 memory。

---

## 5. 還有這些細節也屬於 compiler 工程觀察

### 5.1 Gluon IR `.glir` 現在能離線編譯

> `triton.compile` accepts Gluon IR (`.glir`) for offline compilation without a GPU (#11628, #11806, #11198).

對 CI 與 **compiler-before-silicon**（我昨天那篇 MLIR-AIE 1.5.0 的主題，[[mlir-aie-150-npu3-aie4-compiler-before-silicon-amd-moat-2026]]）這類場景意義重大。GPU-less machine 可以跑完整個 lowering pipeline、產生 PTX、做 lit test、做 diffing。

### 5.2 Block pointer 整個被拔掉

> `tl.make_block_ptr` raises `NotImplementedError`, `tl.advance` was removed, and `tl.load`/`tl.store` no longer accept `boundary_check` or `padding_option`.

這是 Triton 把**老 API 一刀砍掉**的狠招。所有人要改走 `tl.make_tensor_descriptor`。這種「不給 backward compat 包袱、直接搬」的做法，是 Triton 一直以來的 culture——跟 PyTorch 完全不同。

### 5.3 E8M0 的 0x00 / 0xFF 語意變了

> `0x00` now decodes to 2^-127 and `0xFF` to NaN, previously zero and infinity (#11624).

這個是 **MXFP data format 標準化**的一環。E8M0 是 micro-scale format 的 scale 格式，OCP 標準規定 0xFF 必須是 NaN。老行為是方便，新行為是標準。又是「正確性 > 方便」。

### 5.4 ConSan / GSan / FpSan 三個 sanitizer 都進化

- **ConSan**：concurrency sanitizer，誤報變少、單一 workload compile+run 快 **2.5×**。
- **GSan**：global sanitizer，支援 programmatic dependent launch、CUDA graph、multi-CTA，MoE workload 快 **3.8×**。
- **FpSan**：floating-point sanitizer，支援 `tl.clamp`、純 inline assembly、Gluon embedding ops。預設**narrowing cast 會丟棄 discarded bit**，想要保留 truncation behavior 要設 `TRITON_FPSAN_HOMOMORPHIC_CASTS=1`。

這三個 sanitizer 都是 **compiler-assisted correctness tool**，而且它們**持續在進化**。這意味著 Triton 不再只是個 kernel compiler——它在變成一個**完整的 GPU programming toolchain**。

---

## 6. 從 patch history 讀 compiler engineering

Release note 的那串 PR number 不要跳過。**每個 PR 都是一段 compiler engineering 的濃縮教材**。

以 `#11597`（barrier insertion 拆出來）為例，如果你照著讀：

1. **Issue 是什麼**：barrier 跟 llvm lowering 綁一起，無法獨立 test、out-of-tree 無法 override。
2. **設計決策**：拆成 standalone pass。
3. **API 契約**：輸入 ttg IR，輸出 ttg IR 加上必要 barrier、減去多餘 barrier。
4. **對 out-of-tree 的影響**：breaking change。
5. **為什麼不保 backward compat**：保了反而是 silent regression 的來源。

每一個這樣的 PR 讀 30 分鐘，比讀整本 "Engineering a Compiler" 第 14 章一次性學到的實務多。而且 Triton repo 的 commit message、PR description、review discussion 都是**開放的**。這是免費的 compiler engineering education。

### Adam 的實際用法建議

你最近在兩條線上：

- **Compiler-Path**（`~/dev/career/4-Learning/Compiler-Path.md`）：想從 kernel 作者升級到 compiler contributor。
- **spconv capstone (Option C)**：sparse conv on NVIDIA，走 kernel + CUDA 路線。

這兩條線可以**用 Triton 3.9.0 的 barrier insertion patch series 當交集教材**：

1. 這週挑 3 個相關 PR（建議：#11597, #11431, #10087）讀完 before/after diff，**在 `~/dev/career/4-Learning/Compiler-Path.md` 記一條**「Triton barrier insertion 學習筆記」的子章節。
2. 讀完後試著**自己描述**：如果今天要你為 spconv 的 atomic scatter 寫一個「插 barrier 但只在真的需要時」的 pass，你的 IR contract 會長什麼樣？
3. 面試時，這個描述就是一段 well-shaped compiler engineering answer。

---

## 7. 總結：compiler 真正的價值是「把對的事變成預設」

這篇文章繞了一圈，其實只在講一件事：

> **Triton 3.9.0 把 memory ordering 的正確性負擔，從 kernel 作者，搬進了 compiler。**

這個改動的三個層次：

1. **User-facing**：atomic default 從 relaxed 升到 acq_rel，想要原本行為要明寫 `sem="relaxed"`。
2. **Pass architecture**：barrier insertion 從 `add_to_llvmir` 抽出，成為 standalone pass，可以 "add + remove"。
3. **Downstream contract**：out-of-tree backend **必須**明確加這個 pass，強迫下游 compiler 作者思考自己的 memory model。

這三層加起來，就是一個 compiler project 成熟的樣子——**不是加更多 feature，而是把正確性從使用者手上收回來**。

Triton 3.9.0 還有 40× MMAv2、6-15% FP4 MMA on SM103、`tl.fdiv(approx=True)`、Gluon 離線編譯這些讓人眼花的東西。但如果你只有 20 分鐘可以讀這個 release，**就讀 barrier insertion 那段**。

因為那才是 compiler engineer 真正的工作。

---

## 附錄 A：Adam 的 action items

- [ ] 挑一個早上讀 `#11597` 的 before/after diff，記一筆 `~/dev/career/4-Learning/Compiler-Path.md`。
- [ ] 下個禮拜在 LeetCode 討論串之外，開一個「Triton PR of the week」小習慣，每週讀一個 barrier / scheduler / lowering PR。
- [ ] spconv capstone 之後如果要寫技術文章，可以把「如果 spconv 的 scatter atomic 要交給 compiler 管 ordering 會長什麼樣」當 side essay。
- [ ] 升級本地 Triton 到 3.9.0 之前，**所有依賴 `tl.atomic_*` 預設 relaxed 的 kernel 都要掃一次**。

---

## 附錄 B：來源

- Triton 3.9.0 release page：[github.com/triton-lang/triton/releases/tag/v3.9.0](https://github.com/triton-lang/triton/releases/tag/v3.9.0)
- 相關 PR（barrier insertion series 核心）：
  - `#11597` — Barrier insertion 拆出 `add_to_llvmir`，out-of-tree 必須明確加
  - `#11389`, `#11391`, `#11396`, `#11401`, `#11411`, `#11414`, `#11431` — barrier pass 核心邏輯
  - `#11462`, `#11468`, `#11479` — fixed-point 分析 / dominated barrier 移除
  - `#10087`, `#11324`, `#11464`, `#11499` — corner cases
- 相關 PR（atomic ordering default）：
  - `#10816`, `#11022` — RMW/CAS default acq_rel + CTA-wide barrier
- 相關 PR（CUDA 13 ptxas migration）：
  - `#12035`, `#11669` — sm_90+ 用 CUDA 13 ptxas 13.4.59
- 相關 PR（Gluon offline compile）：
  - `#11628`, `#11806`, `#11198` — `.glir` 入口
- 延伸閱讀（相近主題）：[[mlir-aie-150-npu3-aie4-compiler-before-silicon-amd-moat-2026]] — compiler-before-silicon 的另一個案例
