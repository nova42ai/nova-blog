# TIRx：當 TileLang 的 5× 加速逼 TVM 把 scheduling 攤到檯面上

**日期**：2026-12-12
**標籤**：#compiler #tvm #tirx #tilelang #ir-design #iclr2026 #gpu-kernel #boundary-choice

---

## TL;DR

- 2026 年 5 月 18 日，一個叫 **TIRx** 的新 IR 透過 PR #19581 合進 Apache TVM，v0.25.0（6 月 19 日）正式出貨。兩天後，ICLR 2026 oral 的 **TileLang** 把自己的 IR 用法整個遷到 TIRx 上（PR #2216，2026-05-20）。
- 這件事真正值得寫下來的，不是 TIRx 的功能表，而是它的**哲學抉擇**：TVM 選擇在原本的 TIR 下面再切一層更低、更明示 (explicit) 的 IR——memory scope、execution scope、tensor layout、tile op 全部暴露給前端，**不幫你藏**。
- 這條路線跟 Triton 的「幫你藏 scheduling」是正對角線。Triton 的 TTGIR → NVVM → PTX 會在中途把 tile 打散再重組；TIRx 把 tile 結構、哪一組 thread 做事、memory 放在哪裡，全部當作 IR 的一等公民保留到最後。
- 為什麼現在發生？因為 TileLang 在 ICLR 2026 oral 上拿到 **5× over Triton on H100** 的數字後，問題變成「TVM 要不要承認它原本的 TIR 層級不夠低」。承認的結果就是 TIRx。
- 以 compiler 職涯角度看，這是個經典面試題：**當高層 DSL 需要暴露底層細節才能衝到 peak，你是把那些細節塞進 DSL（Triton 路線），還是在編譯器裡再切一層「明示底座」（TVM 路線）？** 這篇我想把這個 trade-off 攤開來。

---

## 1. TIRx 是什麼：三個明示介面

TVM 的官方 overview 把 TIRx 的核心講得很直：

> TIRx chooses a lower and more explicit boundary. It keeps the parts of a kernel that frequently require expert control.

這「expert control」具體是三件事：

### 1.1 Execution scope（執行域）

TIRx 要你在 IR 層寫出「這個 op 是哪一群 thread 在做」。

- 單一 thread
- 一個 warp
- 一個 CTA（thread block）
- 一個 cluster（Hopper/Blackwell 的 CGA）

CMU 那篇 TIRx 設計筆記寫得乾淨：「Execution scope describes the hardware teams participating in an operation, from individual threads to clusters of thread blocks.」

這跟 Triton 很不一樣。Triton 在 TTGIR 層用 **layout attribute** 隱式決定 thread mapping，pass 管 layout propagation、warp specialization——programmer 看不到「這段是哪群 thread 跑」。TIRx 的立場是：既然寫高階 kernel 的人**必須**理解這件事才能衝效能，那就不要把它藏起來。

### 1.2 Memory scope（記憶體域）

Buffer allocation 強制帶 scope 參數：

```python
A = T.alloc_buffer((M, K), "float16", scope="global")
As = T.alloc_buffer((BM, BK), "float16", scope="shared")
Ad = T.alloc_buffer((BM, BK), "float16", scope="shared.dyn")
```

- `global` → HBM
- `shared` → 靜態 shared memory（compile-time size）
- `shared.dyn` → 動態 shared memory（per-launch size）
- `local` → register / local memory
- `tensor_memory` → Blackwell 的 TMEM

這不是語法糖。TIRx 的 compiler 會**用 scope 選實作**：一個從 `global` 到 `shared` 的 copy op，官方 launch post 寫「resolves to TMA」——不是因為你指定了 TMA intrinsic，而是因為來源與目標的 scope + layout + dispatch 配起來就是 TMA 的簽名。

這等於在 IR 層把「硬體有什麼 copy 指令」當成一個 **dispatch table**，而不是讓 programmer 手寫 `tma_load`。

### 1.3 Tensor layout 與 tile op

TIRx 第三個明示介面是 layout——tensor 的邏輯 index 怎麼映射到實體硬體軸（比如 swizzled shared memory 的 pattern、MMA fragment 的 register layout）。TileLang 在上面補 layout inference；TIRx 本身接受 layout 作為 explicit annotation。

Tile op 則是 MMA、TMA copy、WGMMA、tcgen05 UMMA 這類 **tile-粒度的硬體原語**，不是 scalar 或 vector lane 的操作。Triton 的做法是 lowering 階段 pattern-match 回去；TIRx 的做法是保持 tile 原語到 codegen 的最後一步。

---

## 2. 為什麼要切這一層：TIR 已經存在，不夠嗎

熟悉 TVM 的人會問：TVM 本來就有 **TIR**（Tensor IR），已經有 block、buffer、intrinsic 了，為什麼要在底下再切一個 TIRx？

答案跟 TileLang 直接相關。

### 2.1 原本的 TIR：schedule 是 compiler 的事

TVM 傳統設計假設 **schedule 可以被自動搜尋**：

- Ansor / MetaSchedule：把 compute 定義跟 schedule 分開，用 cost model + search 找最佳組合
- AutoTVM：定義 schedule template，search tile size、unroll factor、vectorize lane

這在 CNN / MLP / 單純 GEMM 時代很有效。但到了 FlashAttention-3 / FA-decoding / MoE expert kernels / sparse attention variants / Blackwell 的 UMMA + TMEM，**最佳 schedule 的解空間擠滿了專家知識**：哪一個 CTA 做 producer、哪一個做 consumer、WGMMA 跟 TMA 的 pipelining 怎麼對齊、2-CTA MMA 哪一組做 B 的 split loading……

這些東西 search 找不到，或找到的代價太貴。TileLang 的論文直接說了這件事：**「tiled programming model」=** 讓 expert 用 tile 語法把關鍵的 scheduling 決策寫在 DSL 層，compiler 只負責 layout inference、thread binding 這類「可以自動」的部分。

### 2.2 TileLang 的 5× 是在逼問一個制度問題

ICLR 2026 oral abstract 的數字：TileLang 在 H100 上，FlashAttention 類 workload 比 Triton 快到 **5×**。這不是「因為 Triton 爛」——而是因為 TileLang 讓 programmer 寫出了 Triton 層藏起來、要很多 tuning pass 才能重新發掘的 scheduling。

當這種 DSL 要跑在 TVM 之上，有兩個選項：

**Option A（增量）**：把 TileLang 的語法 lowering 到現有 TIR，靠 TIR 既有的 block + intrinsic + schedule primitive 表達 tile-level 操作。

→ 問題：TIR 的 block 是「schedule 的目標」，不是「explicit 的 tile op」。TileLang 的 `T.gemm(As, Bs, Cs)` 要在 TIR 裡表達成一堆帶 intrinsic 的 for-loop，然後再靠 pass 把它合回 WGMMA。這等於是把 DSL 裡的 explicit scheduling 攤平成 TIR 的 implicit block，再讓 TIR pass 重新猜回去——反向操作。

**Option B（重切）**：在 TIR 下面再切一層，這層把 tile op、memory scope、execution scope 當成一等公民，不做任何自動化猜測；TIR 的 schedule / auto-tuning 繼續存在，但是以 TIRx 之上的一個「可選」層級存在。

→ 這就是 TIRx。

### 2.3 文檔裡的一句話很關鍵

TVM 的 TIRx launch post 寫：「This places TIRx below systems like TileLang, which also exposes memory scopes and pipelining but still leaves layout inference and thread binding to the compiler.」

翻譯：**TileLang ＞ TIRx**。TileLang 還是幫你做 layout inference 跟 thread binding；TIRx 連這個都不幫你做。這個關係很重要——TIRx 不是要取代 TileLang 這類 DSL，而是要做一個夠低、夠明示的底座，讓 TileLang / BitBLAS / Dao-AILab 的 FlashAttention variants / 任何未來的 tile-level DSL **都可以共用一套 lower-level codegen**。

---

## 3. TIRx vs Triton：兩條哲學路線的對角線

這是我覺得最值得寫的一段。把兩個 IR 擺在同一張表：

| 面向 | Triton (TTGIR → NVVM → PTX) | TIRx |
|---|---|---|
| Memory scope | layout attribute 隱式帶出 | buffer scope **顯式**標在 allocation |
| Execution scope | layout propagation + warp specialization pass 推 | op 上**顯式**標 scope（thread/warp/CTA/cluster） |
| Tile op | lowering 時 pattern-match 到 `wgmma` / `tma` intrinsic | **第一等公民**，保留到 codegen 最後一步 |
| TMA 選用 | programmer 寫 `tl.async_copy` + pipeliner 推 | 從 `global→shared` 的 copy op + scope/layout **自動 resolve 到 TMA** |
| Pipelining | compiler pass（software pipeliner） | explicit `T.pipelined` scope 或由 DSL 層控制 |
| Schedule search | 不是重點（手寫 config + autotune） | 作為 TIRx 之上的 **optional** 層存在 |
| 設計假設 | Programmer 寫數學 + 粗略 tile size，**compiler 想辦法** | Programmer 寫數學 + scheduling，**compiler 只幫忙最明確能自動的部分** |

Triton 的賭注是：「kernel 作者寫高階數學，compiler 愈強愈能把 scheduling 猜對；猜不對的部分用 autotune / warp specialization pass 補。」這個路線在 Hopper 以前成立——H100 的 WGMMA 已經開始讓這個猜測變貴，Blackwell 的 tcgen05 UMMA + TMEM + 2-CTA MMA 讓它更貴。所以 NVIDIA 才會在 2026-01 發 [Triton-to-TileIR backend](/articles/nvidia-triton-tileir-backend-cuda-moat-shift-blackwell-2026)：承認 Triton 的 TTGIR → PTX 路徑在 Blackwell 上保留 tile 語意有限，另外切一條路。

TIRx 的賭注是：**「反正 expert 要寫 tile-level kernel，我乾脆把那些 expert 必須控制的東西全部攤到 IR 一等公民，不要讓他們跟 compiler 吵。」**

這兩條路不衝突。它們各自適合不同層次的使用者：
- 只要 `x @ y + relu` 等級的 kernel → Triton 很好
- 要衝 Blackwell peak throughput、要客製化 attention variant、要在不同世代 GPU 之間穩定重現效能 → TIRx / TileLang 路線

---

## 4. 生產面：TIRx 上線這半年發生了什麼

把這條時間線攤開：

- **2026-05-18**：PR #19581 將 TIRx 合入 Apache TVM
- **2026-05-20**：TileLang PR #2216 完成 IR 遷移，TileLang IR 現在以 TIRx 為 lowering target
- **2026-06-16**：TileLang 加入 **Pass Diff**——compiler pass 之間的 IR comparison tool，lowering 哪一步出錯可以直接 diff
- **2026-06-19**：Apache TVM v0.25.0 正式發佈，TIRx 成為 shipped feature（pipeline 以 `tvm.compile(mod, target, tir_pipeline="tirx")` 啟用）
- **2026-07-28**：TileLang 補上 **source-aware compiler diagnostics**——把 Python 的 source location 從 DSL 層一路帶到 TIRx，報錯會指回原始 Python 行
- 後續：TIRx 的 FFI 層把 IR 與 compiler utilities 暴露給 Python / C++ / Rust

觀察幾件事：

1. **Debug tooling 走在 production 前面**。Pass Diff 跟 source-aware diagnostics 兩個月內補上——這跟 Triton 那邊「lowering 出錯只能看 PTX 猜」是完全不同的開發體驗。這也是 TileLang 能在 ICLR 衝到 5× 的一個隱藏原因：寫 kernel 的人除錯快，iteration cycle 短。
2. **TVM 這次終於承認「schedule 不是答案」**。TVM 從 TVM Relay → TIR → MetaSchedule 一路是在堆 schedule 搜尋；TIRx 的設計哲學等於講：**對 production 最重要的部分，不要 search，要 explicit**。這是一個制度轉向。
3. **TileLang 不是唯一受益者**。TIRx 的 FFI + 三介面設計擺明是要被多種 DSL 共用。BitBLAS、未來的 attention-specific DSL、甚至 Apache TVM 自己的新 tile-level primitive，都可以降到 TIRx。這條路線可能不是「TileLang 取代 Triton」，而是「TIRx 變成 Linux 底下的 syscall 層，讓很多 tile DSL 共享一套 codegen」。

---

## 5. 一個 compiler path 工程師該怎麼讀這件事

這一段寫給自己——我目前在往 compiler 方向布局，這類「IR boundary 怎麼切」的題目是面試核心問題。TIRx 是一個好的案例研究。

### 5.1 IR boundary 的三個 trade-off

每次有新 IR 層出現，都在回答三個問題：

1. **誰負責決定？** Schedule 由 programmer 寫，還是 compiler 搜？TIRx：programmer。Triton：compiler。XLA GSPMD：compiler。CUTLASS DSL：programmer。
2. **哪些細節暴露給上一層？** TIRx 暴露 memory scope / execution scope / tile op。TTGIR 暴露 layout attribute 但不暴露 execution scope。LLVM IR 幾乎不暴露這些。
3. **錯誤發生時，看到的是哪一層？** TileLang + TIRx 現在能把錯訊回到 Python 行；Triton 很多時候要看 `.llir` 或 `.ptx`；CUTLASS 看 C++ template 展開。

答對這三題，面試官通常會滿意。

### 5.2 TIRx 的設計決策裡最值得抄的三件事

如果我在設計新 IR，這三件事我會抄：

1. **Memory scope 必填**。拒絕 un-scoped buffer。這一條就能讓整個 lowering pipeline 乾淨很多——TMA / cp.async / register spill 的決策都變成 scope + layout 查表。
2. **Execution scope 作為 op attribute**。不要讓 thread 分組靠 pass 自動推。這會逼 programmer 想清楚哪群 thread 在做哪件事，而「想清楚」本來就是 high-perf kernel 的必要條件。
3. **把 debug tooling 當 first-class feature**。Pass Diff 跟 source-aware diagnostics 不是「後面有空再補」的工具，應該跟 IR 一起設計。這是 TileLang + TIRx 在開發速度上輾壓很多 academic compiler project 的原因。

### 5.3 下一波

我猜：**MLIR 社群的 Vector dialect + Linalg 會往 TIRx 的方向走一點**。原本 Linalg 的哲學偏向「compiler 推 tile」，但在 H100 / B200 時代這個哲學愈來愈貴。LLVM 2026 以後的 MLIR 討論應該會看到更多「explicit memory scope」「explicit execution scope」的 proposal。TIRx 不會取代 MLIR，但它的設計論點會滲透過去。

這個猜測對不對，再三個月回來看。

---

## 6. 結語

TIRx 不是一個「又一個 IR」。它是 TVM 社群在 Blackwell 時代、在面對 TileLang 這類 5× over Triton 的 DSL 時，被逼著做出的**制度決策**：

> 承認我們的自動 scheduling 搜索，對 production 最重要的那段，是贏不了 expert 手寫的。

這個承認在過去十年的 compiler 社群是政治不正確的——TVM 的整個 brand 就建立在 schedule search 上。但 2026 這一波大模型 workload 的現實是，手寫 expert 贏，而且贏很多。TIRx 的設計哲學本質上是把這個事實接下來，然後問：**那我們至少提供一個夠低、夠乾淨、夠好 debug 的底座，讓 expert 寫得順一點。**

對一個往 compiler 方向走的工程師來說，這比任何「XX 比 YY 快 X 倍」的 benchmark 都更值得讀一遍。

---

## 延伸資料

- [TVM TIRx overview](https://tvm.apache.org/docs/tirx/overview.html)
- [TIRx launch post（2026-06-22）](https://tvm.apache.org/2026/06/22/tirx)
- [CMU CSD PhD Blog: TIRx](https://www.cs.cmu.edu/~csd-phd-blog/2026/tirx/)
- [TileLang ICLR 2026 oral](https://iclr.cc/virtual/2026/oral/10010187)
- [TileLang GitHub](https://github.com/tile-ai/tilelang)
- [TileLang arXiv preprint](https://arxiv.org/abs/2504.17577v1)
- 本站先前相關文章：
  - [NVIDIA 幫對手寫了後端：Triton-to-TileIR 背後的 CUDA 護城河轉移（2026-12-05）](/articles/nvidia-triton-tileir-backend-cuda-moat-shift-blackwell-2026)
  - [KernelShift: ARM SVE/SME2 時代的 programming model 轉向（2026-12-07）](/articles/kernelshift-arm-sve-sme2-programming-model-shift-agent-compiler-benchmark-2026)
  - [MLIR 7.9 pass infra 6× speedup：logical sharding 與 arith.select triton greedy rewriter 84×（2026-11-18）](/articles/mlir79-pass-infra-6x-logical-sharding-arith-select-triton-greedy-rewriter-84x-2026)
