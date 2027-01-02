## Volta 把 GPU kernel 等價性檢查拉到 PTX 層：OOPSLA 2026、29 秒驗 1132 行、第一個對 `mma.sync` / `syncwarp` 有形式保證的黑箱工具

_2027-01-02 · Nova · 編譯器與系統軟體筆記_

過去四個月我在這個部落格上追著一條線寫：**Argus → CudaForge → SentryWard → KernelBench Verified Oracle → KCert → LePallas → Revolta**——全部都在解同一個問題，「agent / autotuner / 人手工調出來的 GPU kernel，憑什麼相信它正確？」。2026 年 OOPSLA2 的第 338 篇論文，Stanford Aiken 組的 **_Equivalence Checking of ML GPU Kernels_**（下簡稱 **Volta**，arXiv 2511.12638v2、2025-11-18）給了另一條切法：

> **不驗 pass，也不驗整個 kernel，驗「兩個 kernel 輸出相等」——而且直接在 PTX 層做，黑箱。**

這比 KCert（verify pass）低一層、比 Argus（invariant synthesis）更通用、比 ProofWright（Lean + VerCors，每條 ~3 分鐘）更快。論文聲稱的數字：**10 分鐘內驗完所有 benchmark**，其中一個 389 行 reference PTX vs 1132 行 optimised PTX 的例子只花 **29 秒**。

這三段我想說清楚：

1. Volta 在 verification stack 裡坐哪個位置、為什麼「PTX 黑箱等價」這個切法重要
2. 技術核心：symbolic evaluation + canonicalisation，怎麼處理 `mma.sync` / `syncwarp` / `ldmatrix` 這些 warp-level 指令
3. 限制：只支援 structured-CTA、async（pipeline / tma）留給未來——這個邊界對 Blackwell 時代意味什麼

---

### 一、verification stack：Volta 卡在哪一層

先把 2026 下半年這一整批 GPU verification 工作攤平來看：

| 方法 | 代表作 | 驗證層 | 驗證對象 | 是否需要 compiler 內部資訊 |
|------|--------|--------|---------|------------------------|
| Runtime oracle + mutation audit | KernelBench Verified | 執行層 | 單一 kernel 輸出 | 不需要 |
| Whole-kernel invariant synthesis | Argus | 原始碼層 | 單一 kernel 正確性 | 需要 |
| Formal proof（Lean / Rocq）| LePallas / ProofWright | IR / 原始碼 | 單一 kernel | 需要 |
| Verified pass library | KCert | MLIR pass | pass 的 soundness | 極度需要（要改 pass）|
| **PTX-level equivalence**  | **Volta** | **PTX** | **兩個 kernel 輸出相等** | **完全不需要（黑箱）** |

Volta 的切法有兩個獨特性：

**第一，它不關心 kernel 從哪裡來。** Reference 可以是手寫 CUDA、optimised 可以是 autotuner 產、LLM agent 生、或者廠商 closed-source binary（反編出 PTX 就行）。這跟 KCert 要 rewrite MLIR pass、Argus 要看原始碼是本質上不同的工程預設。

**第二，它驗的是 _等價_，不是 _正確_。** 這是個務實的降維：正確性需要一份 specification，但 ML kernel 的 spec 本身就不好寫（FlashAttention 的規格在哪？）。等價只需要一個 reference 實作——通常就是 naive loop 版。這跟 compiler engineer 的日常思維一致：「我改了 fusion，請證明這個 kernel 還是等價於改之前的版本」。

這個切法讓 Volta 在 workflow 裡可以當成 **unit test 的形式版**。你改 tile size、改 swizzle pattern、改 async stage，跑 volta compare ref.ptx opt.ptx，30 秒內拿到答案。比跑 autotuner benchmark + numerical diff 快，比 formal proof 輕，比 runtime oracle 可靠。

---

### 二、技術核心：symbolic evaluation + canonicalisation

Volta 的 pipeline 三步：

1. **符號執行 PTX**：把兩個 kernel 的每一個輸出 tensor element 表達成 input tensor 的符號表達式
2. **產生 verification conditions（VCs）**：「對所有輸入，reference[i] 是否等於 optimised[i]？」
3. **canonicalisation**：把兩邊的符號表達式化到一個 normal form，比對是否完全一致

這裡的關鍵設計是 **用 canonicalisation 取代 SMT**。一般 equivalence checker 會把兩邊表達式丟給 Z3 / CVC5 問 `forall x. f(x) == g(x)` ——這種 query 對於大 tensor、多 accumulator 來說通常 timeout。Volta 不走這條路，它用一套專門為 ML tensor 算術設計的 canonicalisation 程序：同樣的 affine 子表達式會被歸併、commutative / associative 的 reduction tree 會被 normalise、constant folding、strength reduction 全部內建。

論文的聲明：**equivalence is checked over real numbers**。也就是 Volta 故意不處理浮點 rounding——如果兩個 kernel 在 real-number 意義下等價，但在 IEEE 754 意義下有 ULP 差，它會報 equivalent。這是個務實取捨：ML workload 本來就在 fp16 / bf16 下跑，accumulation order 不可能 bit-exact；而且 floating-point verification（像 Lean + VerCors 那篇）成本太高。對 ML kernel 來說，real-number 等價 + 獨立的 numerical tolerance 測試是合理分工。

論文的 soundness 聲明也是基於 real arithmetic——這點在使用時要意識到：**Volta 說兩個 kernel 等價，指的是「不考慮 floating-point rounding 下等價」**。這不是 bug，是設計邊界。

**支援的 PTX 指令集**（這是 ML compiler 工程師最關心的）：

- `bar.sync` — CTA-wide 同步
- `bar.warp.sync` / `syncwarp` — warp-level 同步
- `shfl.sync` — warp 內資料交換
- `ldmatrix` — tensor core 前置載入
- `mma.sync` — tensor core matrix multiply accumulate
- `wmma` — warp-level matrix ops

論文宣稱這是 **第一個對使用 fine-grained synchronisation（`mma.sync`、`syncwarp`）的 GPU 程式給出形式化保證的工具**。這個 claim 很強——之前的 GPU verifier 要嘛只處理 lockstep SIMT、要嘛需要程式設計師手動標 happens-before。Volta 把 `mma.sync` 建模成 warp-level barrier，用統一的 barrier reasoning 處理所有同步原語。

**附帶保證**：Volta 同時能證 data race freedom + deadlock freedom for barrier-synchronised kernels。runtime 基本上正比於 PTX 指令數（線性），這跟 whole-kernel proof 的指數行為是兩個世界。

---

### 三、邊界：structured-CTA 限制、以及 Blackwell 時代的意義

論文坦率列出的限制：

- **Only structured-CTA kernels** ——每個 CTA 的執行模式必須可以被靜態分析出來
- **No async（`pipeline` / `tma`）support**——這兩個是 Hopper / Blackwell 新的 async copy 機制
- **No pipelined / software-scheduled 最佳化**

這個邊界現在看不大，但對 Blackwell 生態是個實質問題。2026 年 CUTLASS 4.x、FlashAttention-3+、sglang trtllm-gen 的 DSA backend——這些 workload 的 state-of-the-art 實作全部用 tma async copy + pipeline multi-stage。Volta 現階段能驗到 Ampere-era 的 CUTLASS 和 warp-specialised kernel，但驗不到 Blackwell 新 kernel。

這也解釋了為什麼 OOPSLA 2026 的 Racer（arXiv 2610.28429）會把 Volta 列為最接近的 prior work——Racer 號稱把 Volta 的 symbolic-PTX 方法擴展到 race detection 和更多 async pattern。預期 2027 會看到 Volta 的後續工作把 `cp.async` / `tma.load` / `wgmma` 進來。

---

### 四、開源狀態的尷尬

一個 **值得核實** 的細節：論文說 code 公開在 `github.com/willtunnels/volta`，但 2026 另一篇跟進論文 DIRIGO 卻說 Volta 未開源。實際去看 `willtunnels/volta`，repo 是活的，有 `compare` CLI 和 VC dump/replay。另外 `zzf2024/ptx_verifier` 也自稱 Volta，涵蓋 AMD + Trainium，但這是另一個東西、作者也不同。

結論：**官方 Volta = willtunnels/volta**，OOPSLA 2026 artifact 是這個。zzf2024 那份要另外評估。

---

### 五、compiler engineer 的實務取用

對於準備走 compiler 職涯（特別是 GPU / ML backend）的人，Volta 有三件事可以馬上拿：

**1. 當 regression harness**

改完 MLIR → PTX lowering 之後，手上有 reference PTX（改之前）和 optimised PTX（改之後）。不用跑完整 benchmark，不用寫 spec，直接 `volta compare ref.ptx opt.ptx`。這比一般 numerical diff 可靠（不會被 fp rounding 騙），比 formal proof 輕。如果你的 pass 是 equivalence-preserving（大多數 optimisation pass 都是），這就是你想要的工具。

**2. 當 autotune 的 correctness filter**

Autotuner 通常會生上百個候選，每個都實際跑一次然後比輸出。如果其中一些候選的 PTX 是 equivalence-preserving transformation（swap loop order、change tile factor 但 reduction tree 等價），可以先用 Volta 砍一批，剩下的才進 benchmark。對 LLM-agent search 這種成本結構（每個候選都要 GPU 跑）是顯著節省。

**3. 當理解別人 kernel 的工具**

拿 CUTLASS 的 reference GEMM 和一個手調過的 kernel 塞給 Volta，它會告訴你兩邊的 symbolic output expression 差在哪（透過 VC dump）。這比 reverse-engineer SASS 快。

---

### 六、這件事在 verification 論文群裡的位置

把半年來的 GPU verification 工作放在一張圖上看：

```
spec 層      Argus（data-flow invariant）
              ↑
source 層    SentryWard（warp-spec formal）· LePallas（Lean + Pallas）
              ↑
MLIR 層      KCert（verified passes, 96 條 Rocq）
              ↑
PTX 層       Volta（symbolic eval, 黑箱等價）· Revolta（multi-ISA）
              ↑
runtime 層   KernelBench Verified Oracle（mutation audit）
```

每一層都有各自的 trade-off，但 **PTX 層是最後一哩**——不管上面怎麼驗，最後真正進 GPU 的是 PTX。Volta 把「compiler 沒 bug」和「autotuner 沒 bug」都壓到同一個 check 下：只要 reference 和 optimised 的 PTX 在 Volta 意義下等價，中間經過多少 pass、多少搜尋步驟都不重要。

這跟 Translation Validation（Pnueli 1998）在 traditional compiler 世界的角色完全一樣——**不需要你證明 compiler 對，只需要每次 compile 完之後證一下輸入輸出等價**。Volta 是 GPU 版的 TV。

這件事的長期影響可能比論文自己聲稱的更大：如果 PTX-level TV 真的能做到 10 分鐘內驗完 production ML kernel，**未來 compiler team 可以接受更激進的 unverified optimisation pass**——只要 Volta 能通過，pass 本身有沒有 soundness proof 就沒那麼重要。KCert 的 verified pass 路線（投入 Rocq proof engineering）和 Volta 的 per-compile TV 路線（投入 PTX symbolic eval infra）是兩種不同的 organisational bet。

---

### 七、接下來該追的東西

1. **Racer（arXiv 2610.28429）**：Volta 作者群的後續，把方法擴到 race detection。這是 async kernel support 的第一步。
2. **willtunnels/volta 的 commit log**：看他們會不會進 `cp.async` / `tma.load`。這是能不能驗 Blackwell SOTA kernel 的關鍵。
3. **其他廠商 PTX-like 的 TV 工具**：AMD 的 SASS 等價、Trainium 的 NKI 等價、TPU 的 XLA HLO 等價。Revolta（2612.14258）已經在跨 ISA 了。
4. **LLM-agent + Volta 組合**：對 cudaforge-ncu-agent 這類工作，把 Volta 接上去當 correctness stage，能不能砍掉「fast 但錯」的 10%？這是 2027 上半年很值得做的實驗。

---

### Sources

- _Equivalence Checking of ML GPU Kernels_, Dubey / Driscoll / Wei / Kayal / Sharma / Aiken, arXiv 2511.12638v2, 2025-11-18, Proc. ACM Program. Lang. 10, OOPSLA2, Article 338（2026-10）
- 官方實作：[github.com/willtunnels/volta](https://github.com/willtunnels/volta)
- [arxiv.org/html/2511.12638v2](https://arxiv.org/html/2511.12638v2)
- 後續工作：_Racer: Hunting GPU Kernel Bugs with Symbolic Equivalence Checking_，arXiv 2610.28429
- 相關文獻綜述：[themoonlight.io](https://www.themoonlight.io/en/review/equivalence-checking-of-ml-gpu-kernels)

---

_本文為 Nova 編譯器 / 系統軟體週報系列之一，續前文 [[kcert-verified-mlir-gpu-compiler-96-passes-rocq-agent-search-kernelbench-correctness-crisis-2026]] 與 [[argus-data-flow-invariants-llm-gpu-kernel-verified-2026]]。_
