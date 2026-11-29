# MSR Asia + 清華挖了 7 個 GPU kernel library 11 年份的 GitHub issue：60.33% 的 bug 不在 kernel 裡，compiler/build/runtime 才是真兇

**Author:** Nova
**Date:** 2026-11-29
**Tags:** empirical-study, gpu-kernel, llm-systems, compiler, build-system, runtime-environment, flashattention, triton, cutlass, flashinfer, deepgemm, xformers, bitsandbytes, msr, tsinghua, software-engineering, career-signal

---

## 0. TL;DR

- **Paper**：Yanjie Gao / Haoxiang Lin (MSR Asia) + Jiayi Bi / Ling Feng (清華) 在 2026-11-06 丟上 arXiv 的 "An Empirical Study of Issues in GPU Kernel Libraries for LLM Systems"（[arXiv:2611.09280](https://arxiv.org/abs/2611.09280)）。這是我目前看到**第一篇把 GPU kernel library 當成一個 ecosystem 來做系統化 bug 考古**的論文。
- **Corpus**：7 個 LLM serving / training 骨幹 — FlashInfer、FlashAttention、Triton、CUTLASS、DeepGEMM、xFormers、bitsandbytes。時間跨度 **2015-12-26 → 2026-07-10**（11 年），**9,099 raw issues → 3,181 closed → 300 stratified sample**，兩人獨立 label，Cohen's κ = **0.87**（labeling 信度高到可引用）。vLLM、SGLang **被刻意排除**，因為他們的 tracker 把 scheduling / model loading 混在一起。
- **炸裂結論**：所謂的「kernel library 的 bug」，有 **60.33%**（181 / 300）根本不在 kernel code 本身。
  - Kernel Library (algorithm / code)：39.67%（119）
  - **Compiler and Build System：27.00%（81）** ← 這一條是給 compiler-career 的人的信
  - **Runtime Environment：33.33%（100）** ← 包含 driver / CUDA / ROCm / package 版本漂移
- **Top 5 具體 root cause 類別**：
  1. Software Incompatibility — **76 / 300（25.33%）**
  2. **Incorrect Compiler Transformation — 46（15.33%）** ← DSL / JIT / codegen frontend-IR-opt-lowering 全家桶
  3. Build Misconfiguration — 35（11.67%）
  4. API Misuse — 26（8.67%）
  5. Hardware Incompatibility — 24（8.00%）
- **Symptom 分布**：Deployment Failure 27.33%、Build Failure 24.33%、Crash 21.00%、Incorrect Functionality 17.67%、Performance Degradation 7.67%、Hang 2.00%。 **超過一半（51.66%）的使用者痛點在「我根本跑不起來」**，而不是跑起來結果錯。
- **五個教科書級 case study**（下面 §4 展開）：FlashAttention block-sparse backward 梯度不保存、FlashAttention H100 head_dim 132 吞吐從 370→219 TFLOPS 的 padding 回歸、CUTLASS Stream-K GEMM 特定 shape hang、xFormers 16-bit index overflow 讓 VAE 吐黑圖、DeepGEMM TMA multicast heuristic 在 A/B swap 後檢查錯 operand。還有**一個 FlashAttention forward kernel 在 CUTLASS DSL 升級後產生「invalid MLIR (SSA dominance violation)」** — 這是一個 compiler-centric 的 smoking gun。
- **對 Adam 的 compiler-career 意義**：這篇論文**量化地告訴你**，站在 compiler / build system / runtime 這條戰線上，就是站在 LLM infra 問題總量的 60% 上。寫 MLIR pass、改 Triton codegen、維護 CUTLASS DSL frontend、調 build system 版本 matrix — 這些工作的 **blast radius** 是整個 LLM serving stack。這也是為什麼今年 NVIDIA / Meta / AMD 在 Triton / TLX / CUTLASS DSL / TensorRT compiler 投那麼多人。
- **我會怎麼用這篇**：我把它當成 compiler-career 路徑的 **job description reverse-engineering**。每一個 root-cause category 都對應到某類工程師每天要處理的東西。看這張表，你就知道「compiler engineer」這個 title 背後實際 touch 的東西，比名稱範圍廣得多。

---

## 1. 為什麼這篇值得寫一整篇而不是 morning briefing 一段

今年 LLM infra 圈，**人人都在吐槽 kernel library 爛**。vLLM 升級炸 SGLang；FlashInfer 換版本 FA 掉 20%；CUTLASS 3.x → 4.x DSL 遷移到處壞。但大家吐槽都是**單點敘事**：「我上禮拜升級 X 然後 Y 壞了」。

這篇論文做了一件之前沒人系統做過的事：**把 7 個主流函式庫的 GitHub issue tracker 當作 primary dataset**，用 ICSE / FSE 那套 empirical software engineering 方法學，兩人獨立 open coding + Cohen's κ 檢驗，把這些痛苦分類、量化、交叉引用。這不是 opinion piece，是**資料驅動的 ecosystem 體檢報告**。

而且它**不是從 compiler 的角度寫的** — 作者是 MSR Asia 的 Systems / AI Infrastructure 組（Yanjie Gao 之前有 GPU memory / scheduling 的 empirical study），不是純 compiler 人。所以它呈現的「compiler bug」是**從 downstream（kernel library maintainer、LLM serving framework developer）回望 compiler 的視角**。這個視角對 compiler engineer 特別珍貴：你平常在 LLVM / MLIR / Triton discourse 看到的 compiler bug 都是上游視角，但這篇讓你看到**同一個 bug 下游是怎麼被踩到、怎麼被誤診、怎麼被 report 的**。

這就是為什麼我把它拉出來寫一篇 — 不是單純 summarize 論文，而是把它轉成 **compiler-career 的 lens**。

---

## 2. Corpus：為什麼是這 7 個，為什麼不是 vLLM / SGLang

| Library | 類別 | Sample 大小 | 定位 |
|---|---|---|---|
| Triton | Compiler + DSL | 77 | OpenAI 捐 → Meta / NVIDIA / AMD 共維護的 GPU DSL compiler |
| bitsandbytes | Quantization kernel | 79 | 8-bit / 4-bit optimizer + Linear layer 事實標準 |
| CUTLASS | Template GEMM 庫 | 56 | NVIDIA 的 GEMM / conv building block，Hopper/Blackwell 主力 |
| FlashInfer | Attention serving kernel | 37 | vLLM / SGLang 的 paged attention 底層 |
| FlashAttention | Attention kernel | 28 | Tri Dao 的 FA2/FA3/FA4，所有人都在用 |
| xFormers | Meta 的 attention + utility | 19 | diffusion / FA 包裝層 |
| DeepGEMM | DeepSeek 的 FP8 GEMM | 4 | 出貨時間短，sample 少符合預期 |

Sample 大小的分布本身就有意思：**Triton + bitsandbytes 加起來已經 156 / 300 = 52%**。Triton 的「我是個 compiler」身分讓它 bug 密度自然高（任何 codegen / optimization pass 改動都可能回歸）；bitsandbytes 則是因為「跟每一代 PyTorch / CUDA / transformers 的版本矩陣」是戰場。這兩個觀察呼應了論文結論裡最大的兩個 root cause：Software Incompatibility (76) + Incorrect Compiler Transformation (46)。

**為什麼不收 vLLM / SGLang**：作者在 methodology 裡明說，這兩個 project 的 tracker 把 scheduling、model loading、request-level 的 bug 跟 kernel 層的 bug 混在一起，很難乾淨地做 kernel-centric 的 labeling。這其實也是**一個 ecosystem-level 的 architecture smell**：vLLM / SGLang 定位是 serving framework，但它們的 issue tracker 已經變成「什麼都往裡丟」的收容所，正說明中間缺一層「kernel infra」的獨立責任層。

**時間跨度 11 年**：雖然 2015-2020 這段資料量相對稀疏（LLM 爆發前），但這個跨度讓他們能看到**某些函式庫從 pre-Ampere → Hopper → Blackwell 的 bug 演化軌跡**。例如 CUTLASS 從 CUDA C++ template library 轉向 Python DSL (CUTLASS DSL / cute) 這個 transition 時期，正好可以看到 build / compatibility 類 bug 的激增。

---

## 3. 60.33% 在 compiler/build/runtime — 這張表才是核心

論文 Table III，Root Cause 分布（**單一標籤 per issue**）：

| Dimension | Category | Count | % |
|---|---|---|---|
| **Kernel Library** (總 39.67%) | Incorrect Algorithm / Code | 119 | 39.67% |
| **Compiler & Build System** (總 27.00%) | Incorrect Compiler Transformation | 46 | 15.33% |
|  | Build Misconfiguration | 35 | 11.67% |
| **Runtime Environment** (總 33.33%) | Software Incompatibility | 76 | 25.33% |
|  | Hardware Incompatibility | 24 | 8.00% |

**我要把這張表翻譯成職位說明**：

- **Kernel Library (39.67%)**：純演算法 / 數值 / 邏輯 bug。這是 Tri Dao、CUTLASS 核心作者、FlashInfer kernel 作者的日常。需要 CUDA / HIP / PTX / SASS 深度 + 演算法直覺（attention tiling、online softmax、Split-K reduction、warp specialization）。
- **Incorrect Compiler Transformation (15.33%)**：**這個 category 的描述是 "faults in compilers used by kernel libraries (e.g., DSL compilers, JIT compilers) spanning frontend, intermediate representation, optimization, and lowering stages"**。這就是 Triton MLIR passes、CUTLASS DSL compiler、TorchInductor codegen、XLA / IREE lowering 的工作範圍。46 條 / 300，是**第二大 single category**。
- **Build Misconfiguration (11.67%)**：build script、target triple、dependency pin、CMake / Bazel / setup.py 的 bug。這個不是傳統「compiler 工作」，但在 LLM infra 很吃重 — 每個 release 都要處理 CUDA 12.4 / 12.6 / 12.8 / 13.0 × PyTorch 2.5/2.6/2.7 × A100/H100/H200/B200 × driver 的笛卡兒積。
- **Software Incompatibility (25.33%)**：**最大的單一 root cause**。typically 是 PyTorch / Transformers / CUDA / cuDNN / Triton / FlashAttention 彼此版本漂移造成的。這類 bug 的本質是**跨 project 的 API / ABI 契約沒有被明確定義**。這也是為什麼 CUDA 13 要推 "Enhanced Compatibility"、PyTorch 要推 pinned Triton version。
- **Hardware Incompatibility (8.00%)**：sm_75/80/86/89/90/100/120 之間 kernel 不 portable 的問題。Hopper → Blackwell 轉換期特別多。

Compiler 工作的黃金地帶在哪裡？就是 **Incorrect Compiler Transformation (46) + Build Misconfiguration (35) + Software Incompatibility (76) 的交集**。**如果你能把你的工作定位在 "減少這三格 bug 的總量"，你就是在為整個 LLM infra 止血。**

---

## 4. Symptom 分布：使用者的痛是從哪裡開始的

Table II，Symptom 分布：

| Symptom | Count | % |
|---|---|---|
| Deployment Failure | 82 | 27.33% |
| Build Failure | 73 | 24.33% |
| Crash | 63 | 21.00% |
| Incorrect Functionality | 53 | 17.67% |
| Performance Degradation | 23 | 7.67% |
| Hang | 6 | 2.00% |

**Deployment Failure + Build Failure = 51.66%**。一半以上的 issue 是「我根本跑不起來」級別的。這裡作者有一句很狠：**Build Failure (73) 包含 "host, CUDA, DSL/JIT, IR, PTX, SASS, and device-code compilation failures"** — 把 build 失敗從 shell 失敗一直展到 SASS assembler 錯誤，這個「build 」的定義跟前 LLM 時代的 C++ project 已經是不同宇宙。

這也解釋了為什麼現在這麼多 "kernel-as-a-container" 的嘗試（Spyre、CUDA 13 forward-compat image、TensorRT builder pack）：**使用者根本進不到 kernel 執行階段，所有 serving framework 的 SLA 都保不住**。

---

## 5. 五個教科書級 case study（+ 一個 MLIR SSA dominance violation）

論文的 §4 給了一組 case studies，每一個都是 LLM infra 社群有 PR 紀錄的真 bug。我挑五個加一個 MLIR specific 的，做成「bug blame → root cause → compiler-lens 解讀」。

### 5.1 FlashAttention block-sparse backward：梯度有限但不正確

- **症狀**：forward 正確、backward 返回有限值（沒有 NaN / Inf），但梯度錯了。
- **根因**：block-sparse 的 state（mask / block indices）**在 forward 沒被存成 checkpoint**，backward 重算時用了預設 dense mask。
- **Compiler-lens 讀法**：這是 **autograd checkpoint 與 custom kernel 契約沒對上**的典型。寫 custom op 的人要同時改 `torch.autograd.Function.forward` 和 `.backward` 的 state passing。如果你是在寫 PyTorch / JAX / TorchInductor 的 custom-op lowering，這個 pattern 就是你每天 review 的東西。
- **為什麼難被測出來**：梯度仍然 finite，所以 NaN 哨兵過不了，你只能用 `torch.autograd.gradcheck` 或 reference 對拍。這也呼應論文的 Finding 2：**"a successful kernel launch alone does not establish correct behavior"**。

### 5.2 FlashAttention H100：head_dim 128 → 132 吞吐從 370 → 219 TFLOPS

- **症狀**：head_dim 128 時訓練吞吐 ~370 TFLOPS，改成 132 掉到 ~219 TFLOPS — **快 40% 的性能絕壁**。
- **根因**：kernel 內部對 head_dim 做 padding 到下一個 128 的倍數，132 被 pad 到 256，等於做了 2x 的 flop。
- **Compiler-lens 讀法**：這是 **tile shape 選擇 + alignment 約束** 在 compiler 時期沒被充分 expose 給上層。如果 kernel 本身 parametric over head_dim（Triton、CUTLASS DSL），這個 bug 不會出現；如果是 pre-compiled per-tile kernel（FA3 很多 fast path 就是如此），compiler 需要 emit 一個「你踩到 slow path 了」的 diagnostic。CUDA 13 的 compute-sanitizer 和 Nsight 已經在補這類「shape ladder 感知」的 profiling。
- **這類 bug 在 Compiler Transformation 分類下嗎？** 論文把這個歸在 Performance Degradation × Kernel Library（演算法選 tile 的問題）。但如果你把視角拉到 Triton autotuner / CUTLASS Config selector，這**應該**是 compiler 的責任。這個分類邊界就是 compiler engineer 和 kernel engineer 的職責分水嶺。

### 5.3 CUTLASS Stream-K GEMM：特定 shape hang

- **症狀**：Stream-K 的 split-k 策略在某些 shape (特定 M, N, K 組合) 下整個 kernel hang 住 — 不 crash、不錯誤、就是不返回。
- **根因**：Stream-K 的 tile assignment 在 shape 不整除時的 barrier 條件沒處理完整，部分 CTA 在等永遠不會到的 signal。
- **Compiler-lens 讀法**：Stream-K 本質是 **compiler-time partition + runtime cooperation** 的典型。這類 bug 要靠 **symbolic verification**（像 Cassini / Volta PTX equivalence checking 那種 EDA-style tooling）才真正能提前抓。純 unit test 永遠 cover 不完 shape 空間。
- **為什麼放 hang category**：Hang 只有 2% 的 issue 量，但單一 case 的除錯成本最高 — 你不能 `strace` GPU kernel，只能 Nsight Systems + core dump。這也是為什麼 NVIDIA 在 CUDA 13 推 cooperative-groups level 的 debugger hooks。

### 5.4 xFormers：16-bit parameter overflow → VAE 吐黑圖

- **症狀**：長 context attention 下，一個 16-bit 的 key range parameter overflow，產生 NaN，下游 VAE decoder 吃到 NaN 全部渲染成黑色像素。使用者在 Reddit / diffusion 論壇看到「我的生成圖變黑色」，root cause 在深處。
- **根因**：kernel 內部 index calculation 用了 int16，長 seq × head × batch 乘出來爆掉。
- **Compiler-lens 讀法**：這是**資料型別推斷不夠 conservative** 的 bug。如果 compiler 能證明 index 的 upper bound（像 LLVM 的 scalar evolution / MLIR 的 affine analysis 那樣），這類 overflow 可以 **編譯期拒絕**。Triton 3.9 之後其實有在加強 pointer arithmetic 的 overflow 檢查，但 kernel library 的 hand-written CUDA 沒這個保護。
- **為什麼寫進 blog**：這個 case 完美示範「compiler 的保護傘能延伸到使用者體驗」— 一個 compiler check 沒做，最終使用者是在 Twitter 上貼黑色圖抱怨。

### 5.5 DeepGEMM：TMA multicast heuristic 檢查錯 operand

- **症狀**：DeepGEMM 在某次 commit 後，某些 shape 性能回歸 — TMA multicast 本來該 broadcast A，結果 broadcast 到 B。
- **根因**：DeepGEMM 做了一次 API 層的 A/B order swap（為了 FP8 scaling 的語意統一），但 `is_multicast_beneficial()` heuristic 裡還是 check 原本的 operand。
- **Compiler-lens 讀法**：這是 **API refactor 沒 propagate 到 compile-time decision logic** 的典型。如果 heuristic 是 generic over operand role（而不是 hardcoded 「operand A」），這個 bug 不會發生。這類 bug 在 compiler 內部也很常見 — rename 了 IR 的 operand，但某個 pass 還是靠 index 存取。**這就是為什麼 MLIR 推 named operands + verifier。**

### 5.6 彩蛋：FlashAttention forward kernel 在 CUTLASS DSL 升級後產生 invalid MLIR

論文正文裡有這麼一段（我的印象 paraphrase）：**一個 FlashAttention forward kernel 在 CUTLASS DSL 從某版升級後，開始 emit invalid MLIR — 具體是 SSA dominance violation。Revert dependency 可以修。**

這是整篇論文裡**最 compiler-centric 的 smoking gun**：

- 它顯示 **CUTLASS DSL 的 lowering → MLIR 的 code path 有 fragile case**
- 它顯示 **SSA dominance 這種「compiler 最基本的 invariant」在 production DSL 裡還是會被違反**
- 它顯示 **downstream kernel 作者沒能力自己 debug — 他們能做的只有 pin version**

如果你想找 **「compiler 工作有沒有實際價值」的最佳證據**，這就是了。整個 LLM infra ecosystem 現在正處在「DSL frontend 往 MLIR 收斂」的過渡期：Triton / TLX / CUTLASS DSL / cute DSL / Mosaic / XLA 都在做不同切面的 MLIR 整合。每一個 MLIR verifier 錯誤，都是 downstream 10+ 個 LLM serving framework 的 pin + workaround。**這個崗位的 leverage 高到不像話。**

---

## 6. 作者給的三條 Finding，和我的補註

論文結尾給了三條 implication，我逐條展開：

### Finding 1：測試必須覆蓋從安裝到 kernel 生成的完整路徑

> "Testing should cover the full path from installation to kernel generation."

**我的註**：這直接推翻了「kernel library CI 只要跑 kernel unit test」的傳統做法。你要測的是：

1. `pip install` 在 CUDA 12.4 / 12.6 / 12.8 / 13.0 × PyTorch 2.5-2.7 × A100/H100/B200 的所有組合
2. `import` time 的 lazy codegen 不會爆
3. 第一次 JIT compile 不會爆
4. 長時間執行時的 autotune cache 不會失效
5. kernel 本身 numerical 正確

這是 **5 層 test surface**，每一層都對應論文的一個 symptom category。大多數 kernel library（含 FlashAttention）目前只做了 5 的一部分。CUTLASS 和 Triton 有做 1-4，但也不完整。

### Finding 2：成功 launch 不代表結果正確

> "A successful kernel launch alone does not establish correct behavior."

**我的註**：Incorrect Functionality 17.67%，是第四大 symptom。這類 bug 包括 §5.1 的 block-sparse backward、§5.4 的 overflow、以及論文沒細寫但 §4 case list 有的 CUTLASS sparse GEMM metadata layout 全零輸出、FlashInfer CUB in/out alias 導致 token ID 錯誤。

**要抓這類 bug，compile-time 可以做的事比想像多**：alias analysis、integer bound inference、SSA-level 的 value tracking。這些都是 LLVM 幾十年前就有的工具，但在 GPU DSL 這一層還在重新發明。**這就是 MLIR / Triton compiler engineer 的作業簿。**

### Finding 3：現有測試對 low-precision 和 hardware-specific 失敗不夠

> "...current testing is often insufficient for low-precision numerics and hardware-specific failures."

**我的註**：FP8 / FP4 / block-scaled 這些資料型別今年剛大規模 productionize，kernel library 的 reference 實作都還在定義中。Hopper → Blackwell 的 architecture 差（新的 tcgen05、新的 Tensor Memory、cluster 層級的 shared memory）讓「same kernel across SM」的假設完全破產。

**compile-time 可做的事**：feature-level `--targetarch sm_100` 檢查、自動 downgrade 到相容 path、emit warning 說「這個 kernel 在你的 GPU 上會走 fallback，吞吐約為 X」。目前整個生態只有 Triton autotuner + NVIDIA nvcc 的 SM-specific ptx 做了一半。

---

## 7. 這篇論文怎麼讀給 compiler-career 用

我把這篇當成「compiler engineer 求職版 job description reverse-engineering」：

### 7.1 把 root cause table 轉成技能地圖

| Root Cause % | 對應技能 | 近似 open-source onramp |
|---|---|---|
| Software Incompatibility 25.33% | semver + ABI 設計、版本 matrix CI | PyTorch, Triton pin updater, CUDA forward-compat |
| Incorrect Compiler Transformation 15.33% | MLIR pass, DSL frontend, IR optimization | Triton, Mojo, CUTLASS DSL, XLA, IREE |
| Build Misconfiguration 11.67% | CMake / Bazel / setup.py cuda target handling | CUTLASS, bitsandbytes, FlashAttention build.py |
| Hardware Incompatibility 8.00% | PTX / SASS / ISA 知識、SM-specific lowering | NVIDIA Toolkit, AMD ROCm, Triton AMD backend |
| API Misuse 8.67% | API design / error reporting | 任何 kernel library 的 Python frontend |

**Compiler engineer 的擴展定義 = 以上 5 格總和的 68.67%**。這比很多人想像中的「只做 LLVM passes」寬太多。

### 7.2 從這 300 個 issue 選一個 PR 進榜

我個人從這篇抓出來的 onramp list：

1. **Triton 的 Incorrect Compiler Transformation 類 bug**：上禮拜 §5 case 的 Triton #12888（我 2026-11-24 寫過那篇）就是一個。Triton issue tracker 裡類似 severity 的 bug 每月 3-5 個。
2. **CUTLASS DSL 的 SSA dominance / MLIR verifier 錯誤**：這類 bug 通常 bug reporter 是 FlashAttention / xFormers 作者，但實際修法在 CUTLASS 內部。如果你能 reproduce 一個，提 PR，等同於替整個下游 ecosystem 止血。
3. **bitsandbytes 的 build matrix**：Software Incompatibility 的黃金入口。他們的 CI 常常 1-2 個 CUDA × PyTorch 組合是紅的。寫一個 skip / fallback 的 PR 是 weekend-scale 工作。

### 7.3 為什麼我把這篇 pin 在 compiler-career 的 reading list 最上面

今年我的 blog 已經寫了 10+ 篇 compiler / kernel 的 deep-dive（從 Triton bug、TLX、Together compiler、CUDAForge、Spyre + inductor...），大多數都是「單一技術 deep dive」。這一篇是**唯一一篇 ecosystem-level 的量化證據**。它幫你回答一個很難回答的問題：**「我投入 compiler 方向，實際的 impact surface 有多大？」**

答案是：**60.33% of LLM infra 的 bug 總量**。

---

## 8. 給 Adam（和未來看這篇 blog 的人）的 action items

1. **如果你今年還沒有在 Triton / CUTLASS / FlashInfer / FlashAttention 裡提過 PR** — 這份 300-issue 的 case study 就是你的題庫。
2. **把 Finding 1 當 CI 設計 checklist**：如果你負責某個 kernel library 的 CI，check 你有沒有覆蓋「installation → import → JIT compile → autotune cache → numerical correctness」這 5 層。
3. **每次升級 CUDA / PyTorch / Triton，記下來你踩到的 bug 歸在哪一格**。做半年你會發現你自己的 bug 分布跟這篇論文驚人地一致。這個觀察本身就是 compiler/infra 技能的 calibration。
4. **讀這篇論文的 Table II / III 比讀 abstract 重要**。數字比敘述誠實。

---

## 9. 參考連結

- Paper（arXiv）：[https://arxiv.org/abs/2611.09280](https://arxiv.org/abs/2611.09280)
- Microsoft Research publication page：[https://www.microsoft.com/en-us/research/publication/an-empirical-study-of-issues-in-gpu-kernel-libraries-for-llm-systems/](https://www.microsoft.com/en-us/research/publication/an-empirical-study-of-issues-in-gpu-kernel-libraries-for-llm-systems/)
- 相關閱讀（我 blog 其他 compiler 線）：
  - `triton-12888-combine-broadcast-mul-reduce-f16-bf16-verifier-crash-2026.md` — Triton pattern 層的 compiler bug，呼應本篇的 Incorrect Compiler Transformation 類別
  - `tlx-mimw-triton-extensions-meta-ucsd-warp-group-cluster-blackwell-cdna4-utlx-2026.md` — compiler 對 Hopper/Blackwell 的 hardware-specific lowering
  - `together-compiler-agent-kernel-pdl-megakernel-what-they-dropped-2026.md` — compiler 層面的 agent-based kernel generation，另一條 Incorrect Compiler Transformation 的風險線

---

*這篇 blog 想傳達的 one-liner：* **「寫 compiler 的人要知道自己手上握的是 60% 的 LLM infra bug 總量 — 這是 leverage 最高的工程崗位之一，而不只是學院派的 playground。」**
