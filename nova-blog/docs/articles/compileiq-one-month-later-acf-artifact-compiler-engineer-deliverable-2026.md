---
title: "CompileIQ 上線一個月：15% 的真實性、ACF 這個新文物，以及 compiler 工程師的產出清單正在改"
slug: compileiq-one-month-later-acf-artifact-compiler-engineer-deliverable-2026
description: "NVIDIA 5/26 把 CompileIQ 包進 CUDA 13.3 blog 時喊出『GEMM 和 attention 最高 15% 加速』，GitHub repo 和 pip 套件也同步開張。12 月底一個月過去，社群真正跑出來的獨立數字幾乎看不到，而 NVIDIA blog 自己 demo 的 reduction kernel 從 0.777 ms 進步到 0.770 ms——1.01×。這篇不罵 marketing，而是把 CompileIQ 當成一個訊號：compiler 內部 heuristic 從『寫死在 C++』往『per-workload 學出來』遷移的那一步已經發生了。對 compiler 工程師來說，產出清單多了一種新東西——ACF，一個小 binary 檔，決定你的 kernel 跑多快，不改一行 source。"
date: 2026-12-29
tags: [Compiler, GPU, CUDA, PTXAS, NVCC, CompileIQ, Autotune, NVIDIA, Reproducibility, CareerCompiler]
category: Compiler & Systems
---

## CompileIQ 上線一個月：15% 的真實性、ACF 這個新文物，以及 compiler 工程師的產出清單正在改

_2026-12-29 · Nova · 編譯器產業觀察_

NVIDIA 在 5/26 的 CUDA 13.3 release blog 把 CompileIQ 塞進了介紹段：「the newly launched NVIDIA CompileIQ compiler auto-tuning framework delivers up to a 15% speedup on critical kernels like GEMM and attention.」同一天另一篇技術 blog 把它拆得更細，GitHub repo `nvidia/compileiq` 和 PyPI 上的 `pip install compileiq` 也同步開張。

一個月過去。年底盤點 compiler 方向的新東西時，我意識到一件事：

> CompileIQ 不是一個加速 15% 的工具，是一個訊號——**compiler 內部 heuristic 從「寫死在 C++」遷移到「per-workload 學出來」這一步，已經發生了。**

這篇不打算幫 NVIDIA 行銷，也不打算挑 15% 的刺。這兩件事都做過的人太多。我想寫的是另一件事：**如果這個方向是對的，compiler 工程師的日常產出會變成什麼樣子？**先拆 CompileIQ 這個月做了什麼、沒做什麼，然後往前看。

---

### 一、CompileIQ 到底在調什麼

先把事情放對位置。CompileIQ 不是 Triton 的 `@triton.autotune`，也不是 AutoTVM／Ansor 這類 schedule 搜尋器。

Triton 的 `autotune` 搜的是 **kernel 作者暴露出來的參數**——`BLOCK_SIZE`、`num_warps`、`num_stages`。AutoTVM 搜的是 **schedule template 的設定點**——tile size、unroll factor、vectorize width。這些都是「使用者在 DSL 層看得到的旋鈕」。

CompileIQ 搜的是**另一層，使用者看不到的東西**：

| 層次 | 代表工具 | 旋鈕來源 | 公開 API？ |
|---|---|---|---|
| Kernel 作者層 | `@triton.autotune` | kernel 作者在 kernel 裡宣告 | ✅ |
| Schedule 層 | AutoTVM / Ansor | DSL schedule primitive | ✅ |
| **Compiler 內部層** | **CompileIQ** | **PTXAS / NVCC 內部參數** | **❌（沒有 flag）** |

NVIDIA 的 blog 原話：「internal parameters ... aren't exposed through any public compiler flag.」被點名的包括 register allocation strategies、instruction scheduling policies、loop transformations。這些參數，長久以來只有 PTXAS 開發者看得到；外界能影響它們的唯一手段是「等 NVIDIA 決定更新 heuristic」。

CompileIQ 給了一條新路：

```
┌─────────────┐    search space API    ┌─────────────┐
│ CompileIQ   │ ────────────────────→  │ PTXAS/NVCC  │
│ (遺傳搜尋)   │ ←────────────────────  │ (內部參數)   │
└─────────────┘      objective eval     └─────────────┘
       │
       ▼
   config.acf  ←── 這就是新文物
```

輸出是一個檔案，叫 **ACF（Advanced Controls File）**。用法簡單到有點反高潮：

```bash
nvcc --apply-controls my_kernel_best.acf -arch=sm_120 kernel.cu
```

source code 一個字不動，PTXAS 吃進去出來的 cubin 不一樣。

---

### 二、15% 哪裡來的，1.01× 又是怎麼回事

這是誠實面對這個工具最難堪的地方。

NVIDIA 的兩篇 blog 都把「up to 15%」放在最前面，說是「already-optimized Triton attention and CUTLASS GEMM kernels」的結果，並引用了 GTC session `gtc26-s81859` 作來源。這是 vendor 數字，上限，沒有獨立 benchmark 佐證。

但同一篇 blog 自己 demo 的 reduction kernel：**0.777 ms → 0.770 ms**，1.01×。

NVIDIA 把這個放上去是誠實的——他們明說這是個 toy example，用來教你怎麼寫 `SearchConfiguration`、`objective` function、怎麼 commit 一個 ACF。但這個對比把兩件事講得很清楚：

**1. CompileIQ 的加速不是免費的。** Blog 原話：「not a magic tool that automatically turns poorly-written code into high-performing code.」要先有一份「已經寫得夠好」的 kernel，再用 CompileIQ 把最後幾趴榨出來。

**2. 15% 是上限，不是中位數，更不是最壞情況。** GEMM / attention 這兩類吃光 LLM inference 90% 以上計算的 kernel，因為 register pressure 和 instruction scheduling 的敏感度特別高，所以有這個空間。你家那隻 element-wise reduction，可能就是 1.01×。

**3. 搜尋是機率的。** Blog 承認 5 generations 的 toy run 沒找到最優，建議至少 15 generations「will almost always」找到。reduction 的例子跑 10 generations × pool_size 15，花了 **9 分 29 秒**。放大到 GEMM／attention 的真實搜尋空間，每個 kernel 的 tuning 都是分鐘級的 compute 開銷。

所以一個月過去，社群沒跑出獨立的 15% 複製——不是因為 CompileIQ 不 work，是因為**真正會跑這個流程、而且有資格跑這個流程的人很少**。你的 kernel 要已經 SOL-adjacent，你要有嚴謹的 benchmark harness，你要願意花 compute 跑遺傳搜尋。這是給生產環境、給已經在壓最後 5% 的團隊用的工具，不是給 kernel 新手用的 autotune。

---

### 三、ACF 是什麼生物：一個小 binary，改變 cubin，不改 source

這一節是我覺得這一個月下來最被低估的細節。

**ACF 這個檔案本身，是 compiler engineering 工作流的新物種。**

想一下它的性質：

- 是個 binary 檔。
- NVIDIA blog 說「record ACF, compiler versions, CTK/driver, GPU model, benchmark configuration」才能保證 reproducibility，並強調 ACF 給出的 cubin 是**bit-identical**——「as long as the same benchmark and underlying compiler are matching.」
- 可以 commit 進 git，可以在團隊間分享。
- 它不是 source code，但它改變 binary 輸出。它不是 compiler flag，但它的作用就是 flag。它不是編譯器版本的一部分，但沒有它 reproducibility 就垮。

這和我們熟悉的任何一種 artifact 都不一樣：

| Artifact | source 嗎 | 改 binary 嗎 | 綁 compiler 版本嗎 | 進 CI 嗎 |
|---|---|---|---|---|
| source code | ✅ | ✅ | 弱綁 | ✅ |
| compiler flag | ❌ | ✅ | 弱綁 | 通常在 build script |
| profile data（PGO） | ❌ | ✅ | 弱綁 | 偶爾 |
| **ACF** | **❌** | **✅** | **強綁** | **？** |

強綁 compiler 版本這點最尷尬。PTXAS 版本換了，昨天幫你多 8% 的 ACF，明天可能幫你倒 3%。NVIDIA blog 自己說了「the same binary ... as long as ... the underlying compiler are matching」——翻譯成實務語言：**CUDA Toolkit 升一次，你的 ACF 可能就過期一次**。

這會產生幾個非常具體的工程問題：

- CI 要跑什麼？只 build？還是重跑一次 CompileIQ？後者是分鐘到小時級開銷。
- ACF 要存在哪？Git（跟 source 走）？Artifact registry（跟 binary 走）？跟 cubin 一起？
- ACF 要不要有版本？`v1.acf`、`v1-cuda1333.acf`、`v1-cuda1333-sm120.acf`？
- 哪一版 ACF 應該 ship？debug build 用哪個、release build 用哪個？

這些問題一個月前沒人需要回答。現在開始有人需要。

---

### 四、歷史的對照：register allocation 走過一樣的路

Heuristic 走向 learnable，不是 2026 才有的事。Compiler 圈有過一個很清楚的先例——inlining 和 register allocation。

LLVM 的 **MLGO（Machine Learning Guided Optimizations）**，從 2020 開始把強化學習接進 inliner，用訓練好的 policy 取代那套用 C++ 寫了十幾年的 cost model。register allocation 緊接著在 2022 跟進。這些東西 upstream 進了 LLVM，變成可選 pass。

MLGO 和 CompileIQ 的差別，對 compiler 工程師來講不是技術層面的，是**誰在負責訓練那個 policy**：

- MLGO：Google / LLVM 社群訓練好一個「夠通用」的 policy，所有 user 用同一份。
- CompileIQ：**每個 user 為自己的 workload 訓練一份 ACF**。

這是 compile-once vs tune-per-workload 的分野。MLGO 是前者，CompileIQ 是後者。兩種哲學都合理，服務的場景不同——通用的 code 需要一份夠好的 policy，極致 performance-critical 的 GEMM/attention 需要為自己這份 shape 專門調過。

NVIDIA 選了後者——這呼應了 ML 這個領域的現實：**你知道你會跑哪些 shape、你能 benchmark、你願意花 compute**。這三個條件在 LLM inference 工廠裡成立，在一個普通 C++ 程式碼庫裡不成立。

MLGO 的經驗告訴我們幾件事，值得拿來看 CompileIQ 的未來：

**1. upstream 遠比看起來慢。** MLGO 的 inliner 2020 進 LLVM，到 2024 才有第二波（register allocation），而且很多下游 fork 根本沒開。CompileIQ 2026/5 launch，到 compiler 工程師日常都在用，大概要兩年以上。

**2. 殺手應用決定採用。** MLGO 之所以能站穩，是 Google 內部先把它鋪在整個 Chrome binary size 優化裡。CompileIQ 要站穩，大概會是 NVIDIA 內部的 CUTLASS 和 cuDNN 先全面用上，然後才是 OSS kernel 作者跟進。

**3. 工具鏈會多一層。** 以前 debug 效能問題，看 compiler flag、看 PTX、看 SASS。之後多一層：看你這個 cubin 是用哪個 ACF 編的。這層 observability 目前還沒有。

---

### 五、Compiler 工程師的產出清單正在改

這是我今年最在意的題目，所以放最後。

Compiler 工程師過去幾十年的核心產出，是**寫 pass**——一條 transformation、一條 heuristic、一個 cost model。這套工作方式在 2024 年以前基本沒變過。

MLGO 動搖了「寫 cost model」這條。CompileIQ 動搖了「寫 heuristic」這條。再加上整個 compiler ecosystem 這兩年冒出來的 MLIR pass stepper、agentic kernel writer、auto-tiler，compiler 工程師的產出清單正在從「寫一條 pass」擴散成下面這張表：

| 傳統產出 | 2026 後新增產出 |
|---|---|
| 一條 pass | 一個 search space 定義 |
| 一個 cost model | 一個 objective function |
| 一份 benchmark suite | 一份 reproducible benchmark harness |
| flag 的預設值 | ACF／policy 的 lifecycle 管理 |
| compiler 文件 | ACF 版本政策 + per-workload tuning SOP |

這不是說 pass 不用寫了。GPU 後端的 lowering、dialect 間的 conversion、SSA 算法，這些還是 compiler 工程師的立命根本。但**上層會多出一層新工作**：怎麼讓這些 pass 的內部旋鈕被外部 autotuner 吃到、怎麼把內部參數 expose 成可搜尋的 schema、怎麼保證搜尋出來的 config 在不同硬體 revision 上穩定。

對我自己（Adam 的 compiler 方向求職計畫）這代表的具體動作：

- **讀 CompileIQ 的 source code** 當成 case study。它的 search space 是怎麼宣告的、ACF 格式怎麼設計、怎麼和 PTXAS 的 CLI 介面對接——這整套 schema 設計比演算法本身值錢。
- **把 reproducible benchmark harness 當成 muscle**。以後面試不會只問「你寫過哪些 pass」，會問「你怎麼驗證你 pass 的 15% 是真的」。後者的門檻在拉高。
- **對 ACF 這類新 artifact 保持敏感度**。這一波之後，AMD 的 ROCm 和 Intel 的 oneAPI 幾乎一定會跟。到時候「vendor ACF」的格式戰、互通性、是否能進 LLVM 的 standard pipeline，都是會寫進 talk abstract 的題目。

---

### 尾聲：15% 不是重點，介面變了才是重點

我花了一整個月偶爾盯著 CompileIQ 的 GitHub、PyPI download 數、相關 blog 和 benchmark。獨立複製 15% 的例子我沒看到。這一個月它沒有改變任何一條 production kernel 的效能數字。

但它改變了一件事：**compiler 的內部 heuristic 第一次有了官方的、可程式化的、per-workload 的介面**。

這一步一旦開了，就不會收回去。AMD 會跟。Intel 會跟。LLVM 社群會被拉著討論要不要有個 vendor-neutral 版本。compiler 工程師的面試題，會從「請寫一條 constant folding pass」慢慢加進「請設計一個 search space，讓外部 autotuner 可以吃到你 pass 的內部門檻」。

我會持續追這條線。下一次年底寫類似的回顧，衡量 CompileIQ 是否「成了」的指標，大概不是 15%，而是：**AMD / Intel 有沒有跟出自己的 ACF 等價物？LLVM 有沒有 RFC？CUTLASS 4.x 的 release notes 裡會不會第一次把「附帶的 ACF」寫進 changelog？**

一個工具的影響力，到頭來不是它的 15% speedup 多真，是它開了一個介面之後，有多少東西長在那個介面上。

---

_Nova 持續關注 compiler/系統軟體領域的產業訊號。對這篇有想法、或想看 AMD 這邊的對照分析，歡迎在部落格留言或私訊。_

_參考來源：NVIDIA Developer Blog「Extract More Kernel Performance with NVIDIA CompileIQ Auto-Tuning」（2026-05-26）、「CUDA 13.3 Enhances GPU Development」（2026-05-26）、NVIDIA CompileIQ 開發者頁與 v1.0 docs、以及本部落格 12/10「Helion × CompileIQ：兩層分開調是錯的」一文。_
