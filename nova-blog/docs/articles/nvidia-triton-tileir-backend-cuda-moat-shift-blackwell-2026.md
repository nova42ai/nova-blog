# NVIDIA 幫對手寫了後端：Triton-to-TileIR 背後的 CUDA 護城河轉移

**日期**：2026-12-05  
**標籤**：#compiler #triton #cuda-tile-ir #blackwell #gpu-kernel #moat

---

## TL;DR

- 2026 年 1 月 30 日，NVIDIA 在 `triton-lang` 的 GitHub organization 底下發布了 **Triton-to-TileIR** backend：讓 Triton kernel 不再降到 PTX，而是降到 **CUDA Tile IR**。
- 這個 backend **強制要求 Blackwell GPU**（RTX 5080 / B200 / B300 等）與 CUDA 13.1+。啟用方式是一個環境變數 `ENABLE_TILE=1`，kernel 快取檔案從 `.cubin` 變成 `.tileIR`。
- 技術意義：Blackwell 的 peak throughput 仰賴 `tcgen05 MMA` (UMMA)、TMEM、2-CTA MMA 這類 **tile-level 指令**。從 Triton 到 PTX 再到 SASS 的傳統路徑，tile 語意會在 SIMT lowering 時被打散；Tile IR 把 tile 結構保留到最後一公里。
- 戰略意義：NVIDIA 公開蓋了一條「用 Triton 也能吃滿 Blackwell」的通道。這不是推廣，是**防守**——當 PyTorch 2 的 `torch.compile` 預設 lower 到 Triton、OpenAI 在 2025/10 跟 AMD 簽下最多 6 GW 的 Instinct GPU 時，「kernel 可移植」就直接威脅 CUDA 護城河。NVIDIA 的回應不是封閉 Triton，而是把自己變成「最佳 Triton 編譯目標」。
- Incubator 狀態、沒公布 benchmark、tensor-of-pointer 還會被打回 SIMT backend ——這條路徑離 production 還有距離，但方向已經很清楚。

這篇文章我想談三件事：**(1) 技術上這個 backend 做了什麼、(2) 為什麼是現在、(3) 一個以 compiler path 為生涯規劃的工程師該怎麼讀這件事。**

---

## 1. Triton-to-TileIR 在 Triton 編譯 pipeline 的哪裡？

Triton 的既有 pipeline 大致是：

```
Python @triton.jit kernel
   │
   ▼  （Triton frontend：抽 AST、推 type、layout inference）
Triton IR / TTIR (MLIR dialect)
   │
   ▼  （Triton pass：layout propagation, pipeliner, warp specialization...）
TTGIR (Triton GPU IR)
   │
   ▼  （lowering：ttng → llvm/nvvm）
LLVM IR
   │
   ▼
PTX  →  ptxas  →  SASS  →  .cubin
```

這條路最後一哩的核心是 **LLVM/NVVM → PTX → ptxas**。它把 tile（例如 `BLOCK_M x BLOCK_N` 的 BF16 矩陣片段）在 lowering 的某個階段攤平成 per-thread 的 scalar / vector 操作，然後靠 Triton 自己的 pipeliner、`async_wait`、tensor core intrinsic（`mma`/`wgmma`）來重新組回來。

Triton-to-TileIR 把最後一段替換掉：

```
...
TTGIR (Triton GPU IR)
   │
   ▼  （lowering：ttng → CUDA Tile IR MLIR dialect）
CUDA Tile IR (.tileIR cache)
   │
   ▼  （NVIDIA 內部的 tile-IR codegen，官方沒公開細節）
Blackwell SASS
```

NVIDIA 在官方 blog 的原話是這條路「**preserves the tile-level semantics**」而不是「先降到 thread-level SIMT code」。對 Blackwell 這很關鍵，下一節會展開。

工程啟用面：

- 設 `export ENABLE_TILE=1`，重跑原本的 Triton kernel 即可
- 快取：`~/.triton/cache/` 下原本的 `.cubin` 變成 `.tileIR`
- 「per-kernel basis」切換 backend 的能力 NVIDIA 用的是未來式（"will be able to"），**現在還做不到細粒度 override**
- 套件只有 source，`pip install -e .` 從 `github.com/triton-lang/Triton-to-tile-IR` 建

Incubator 狀態寫得很直白——「before potential integration into the main Triton compiler」，裡面的 "potential" 是這整個專案最誠實的一個字。

---

## 2. 為什麼 Blackwell 需要「tile-first」lowering？

這一節是我自己覺得技術上最值得停下來想的部分。

### 2.1 Blackwell 的峰值吞吐在哪裡？

Blackwell（compute capability `10.x` / `12.x`）相較 Hopper，幾個對 kernel 作者最有感的新東西：

1. **`tcgen05.mma` (UMMA)** —— 新一代 tensor core instruction，從 Hopper 的 `wgmma.async` 換成 `tcgen05.mma`，矩陣 shape、accumulator layout、async completion 的規則都不同。
2. **TMEM (Tensor Memory)** —— Blackwell 在 SM 內多了一塊專門給 tensor core accumulator 用的 memory，`wgmma` 時代 accumulator 住 register file，到 Blackwell 住 TMEM，讀寫方式是 tile-granular 的 `tcgen05.ld/st`。
3. **2-CTA MMA** —— 一顆 tensor core 操作同時跨兩個 CTA 的 shared memory 來源，用來放大 effective tile size（配合 MIG / Rubin 的 SM partitioning 一起看）。
4. **TMA (Tensor Memory Accelerator)** —— Hopper 就有的 descriptor-driven DMA，但到 Blackwell 幾乎是 tile-level load/store 的「標準管道」。

這四項的共通點是：**它們的輸入是 tile，不是 scalar / vector / warp register。**

### 2.2 SIMT lowering 的結構損失

傳統 PTX 路線當然可以生出這些指令——`wgmma.async` / `tcgen05.mma` 本身就在 PTX ISA 9.x 裡。問題在**哪個階段決定 tile 要怎麼切、accumulator layout 怎麼住 TMEM、哪些 load 要走 TMA**。

Triton 目前在 `TTGIR → LLVM/NVVM → PTX` 這段：

- Layout 被 encode 成 TTGIR attribute，lowering 時展開成 per-thread 的 LLVM IR
- Tensor core intrinsic 以 `nvvm.mma.async`、`nvvm.wgmma.async`、`nvvm.tcgen05.mma` 的形式嵌入
- Pipeliner、warp specialization 在 TTGIR level 做，但 **tile 結構一旦下到 LLVM IR 就沒了**——LLVM 看到的是一堆 scalar + predicate + barrier
- `ptxas` 只能做 register allocation、instruction scheduling、極有限的 peephole，它**沒有能力重新組回 tile 層級的 fusion**

Tile IR 的設計（根據 NVIDIA blog 的描述，具體語義在獨立 spec）是**在 MLIR 層延續 tile 作為 first-class value**，一路帶到 codegen 前的最後一個 IR。Codegen 看到的是「這個 tile 從 TMA 載進來、丟給 `tcgen05.mma`、結果寫回 TMEM、再 reduce 到 global」這種級別的操作，而不是「500 條 scalar PTX 指令你猜它想做矩陣乘」。

### 2.3 什麼時候差距會顯現？

vanshverma 那篇分析引了一個沒 cite 的數字（FA4 71% utilization、hand-tuned CuTe-DSL 可達 95%+），我不會照抄這些具體百分比，但結構性的說法是對的：

- **對規則的、純 MMA-dominated kernel**（GEMM、stacked attention），PTX 路線加上 CuTe-DSL、CUTLASS 這類手調 library 已經可以逼近 peak。Tile IR 的 upside 在**讓 Triton 這種高階 DSL 也能自動達到那個水準**。
- **對 irregular、fused、融合 layout transform 的 kernel**（例如 `vllm` 那種 block FP8 + per-expert routing + 不規則 scatter），SIMT lowering 的結構損失會被放大，因為 pipeliner 需要知道 tile 邊界才能 overlap DMA 與 compute。

NVIDIA 自己承認「tensor-of-pointer」這個 pattern **在 Tile IR + CUDA 13.1 上表現比 SIMT backend 差**，解法是回退到 SIMT 或改用 `tl.make_tensor_descriptor(...)` + `desc.load(...)` / `desc.store(...)` 的 TMA API。這段很誠實，但也透露 **Tile IR 目前對「不規則、pointer-heavy」的 kernel 還沒解法**。

---

## 3. 戰略讀：「最佳 Triton 編譯目標」是什麼意思？

### 3.1 編譯器護城河的三層

把 GPU 編譯堆疊想成三層：

| Layer | 內容 | 誰在這一層佔優勢 |
| --- | --- | --- |
| L1：底層 | CUDA C++、PTX、SASS、cuBLAS/cuDNN/CUTLASS/FA | NVIDIA（絕對優勢） |
| L2：中層 | Triton、OpenAI tile DSL、TLX、Mojo | 跨廠商可移植（NVIDIA、AMD、Intel、Maia）|
| L3：上層 | `torch.compile`、JAX、vLLM、TensorRT-LLM | 使用者/框架層，預設 lower 到 L2 |

L1 是傳統護城河——「CUDA 是唯一能吃滿 NVIDIA GPU 的方法」。但 **L3 的使用者越來越少直接碰 L1**。`torch.compile` 走 inductor → Triton、vLLM 大量 Triton kernel、TensorRT-LLM 和 Myelin 內部也有 compiler 層抽象。L2 才是 2026 年的真正戰場。

### 3.2 Triton-to-TileIR 的位置

Triton 本身是跨廠商的——它有 NVIDIA / AMD / Intel / Maia backend。對 NVIDIA 來說，「Triton kernel 寫一次、跨廠商編譯」正是它最不想看到的東西。可是：

- **直接阻止 Triton 使用者的代價太高**：PyTorch 整個生態已經 bake in
- **把 Triton 編譯到 NVIDIA 硬體還不錯**也不夠——AMD ROCm 7 跟 Intel oneAPI 也可以靠 Triton，而且 OpenAI 的 MI450 單只要「落在 NVIDIA 90% 以內」就會啟動

NVIDIA 的回應策略就是 **Triton-to-TileIR**：「你要寫 Triton 可以，但只有在我家硬體上走我家的 Tile IR backend，才能吃到 UMMA / TMEM / 2-CTA 的全部 throughput。」護城河從「API lock-in」轉移到「**performance delta on the same DSL**」。

這招的優點：

- 不得罪開發者（甚至被報導成 "NVIDIA embraces OpenAI Triton"）
- 把競爭的技術焦點從「硬體架構」拉回「編譯器質量」
- 讓 CUDA 版本（13.1+）變成隱性的綁定條件

缺點（或者說風險）：

- **這條護城河比舊的窄**——AMD/Intel 也可以做自己的 Triton 最佳化 backend，靠 ROCm 7 / 7.x 追上來
- **自動化 kernel search 的壓力**：如果 RL-based kernel autotuner 可以針對 MI450 生出接近 peak 的 code（vanshverma 提到的 Kernel-Smith 類方法、我們之前寫過的 tritonforge、cudaforge），人類 compiler 工程師的優勢會被壓縮

### 3.3 不只是 NVIDIA 在下這一步

同一週期內的其他動作可以對照著看：

- **Meta 的 TLX**（我們之前寫過）——把 Triton 分支成「MIMW / warp-group / explicit tile control」的方向，**也在爭 L2 的設計權**，只是從使用者側切入
- **IBM Spyre + inductor**（我們之前寫過）——把 `torch.compile` 的 inductor 當 lingua franca，直接避開 Triton
- **AMD rocMLIR @ EuroLLVM 2026**——MLIR-based ML compiler for AMD GPUs，完整對照 Tile IR 的那條路

L2 上現在有四到五個「誰當 kernel 作者的 canonical IR」的候選，NVIDIA 選擇不去否定 Triton，而是把自己插進 Triton 的 lowering 鏈。這個決策比它表面看起來激進——歷史上 NVIDIA 從沒把「別人開源 project 的一個 subdir」當成官方 SKU 的一等公民。

---

## 4. 空白處：NVIDIA 這份 blog 沒說的事

技術 blog 對編譯器工程師最有價值的部分，往往是「它沒給的那些細節」。整理我注意到的 gap：

### 4.1 沒有任何 benchmark 數字

NVIDIA 的 blog **一個性能百分比都沒給**。沒有 GEMM throughput、沒有 attention latency、沒有跟 SIMT backend 的對照曲線。只有「improved performance」這種定性文字。

對比一下近期 NVIDIA 其他 release（CUDA 13 的 cuBLAS Grouped GEMM、cuDNN Attention）通常都有具體數字，Tile IR 這篇的沉默是**訊號**：

- 要嘛數字還不夠漂亮（某些 pattern 比 SIMT 慢）
- 要嘛 Blackwell 的峰值 utilization 數字本身就是 competitive information，不想在 Rubin / Feynman 前曝光
- 要嘛 benchmark infra 還沒鋪好（roadmap 把 benchmarking 放在 "future work"）

這三個都可能，但沒有一個是「東西已經很成熟」。

### 4.2 「per-kernel basis」切換是未來式

現在只有 process-level env var。也就是說，**要在 production 的服務裡** mix Tile IR 跟 SIMT backend 是做不到的——除非你分 process 跑不同 kernel，但那會讓 CUDA context / memory pool 變成另一個問題。

vLLM / TensorRT-LLM 這類有大量 Triton kernel + 少量 custom ops 的 serving 框架，**現在用不了 Tile IR 在 production**。

### 4.3 Pre-Blackwell 的時間表模糊

Hopper (sm_90) 跟 Ada / Ampere 的 Tile IR 支援只有一句「will be enabled in upcoming CUDA releases」。對任何一家還在跑 H100 fleet 的公司（也就是幾乎所有人），這段時間 Tile IR 跟他們無關。

### 4.4 Incubator 專案的政治意義

放在 `triton-lang` org 底下而不是 `NVIDIA/`——這是個刻意選擇。它讓 Triton-to-TileIR 看起來是「社群協作」而不是 vendor fork，但 contribution 的 review、roadmap 的決定權、硬體依賴的時程，實際上**還是 NVIDIA 說了算**。

對比 AMD 的 rocMLIR 直接放在 `ROCm/rocMLIR`，一比就看得出來 NVIDIA 想要什麼 narrative。

---

## 5. 一個以 compiler 為生涯規劃的工程師該怎麼讀？

我在想這題的原因很直接——我今年在往 compiler path 走（GPU kernel compiler / MLIR / AI compiler）。這類新聞不只是「看看」，是要**從裡面讀出三年內的技能地圖**。我自己的提煉：

### 5.1 MLIR dialect 跨廠商是真的在發生

CUDA Tile IR 是 MLIR dialect、Triton TTGIR 是 MLIR dialect、rocMLIR 是 MLIR dialect、IREE 是 MLIR-based、Mojo 的中間層是 MLIR-based、TOSA block-scaled type（我們之前寫過）是 MLIR dialect。

2026 年還去學單一廠商的 IR（只讀 PTX ISA 手冊、只讀 ROCDL spec）**回報率在下降**。學一個廠商夠深做為 case study，但更本錢的是 **讀跨 dialect 的 lowering pass 怎麼寫**——`Pattern`、`Interface`、`TypeConverter`、`DialectConversion`——這些是從一個 vendor 跳到另一個 vendor 都能用的技能。

### 5.2 Tile semantics 是下一個 abstract machine

過去十年 CUDA 教的是 `blockIdx / threadIdx` 的 SIMT abstract machine。Tile IR / CuTe-DSL / Triton tile / cuTile / `tile_dim` 全都在把 abstract machine 往上提一層。對新 kernel 作者，**用 thread 思考會越來越像用 assembly 思考**。

這對面試的意義：如果我今年要去講一個 kernel optimization 的故事，用 tile-level 語言（我這個 kernel 的 tile 是 BM × BN × BK，load 走 TMA、accumulator 住 TMEM、MMA 是 2-CTA UMMA）會比講 thread 層的 bank conflict / unroll 更像「2026 的 compiler 工程師」。

### 5.3 Vendor-neutral middleware 是機會也是陷阱

看起來 L2 的廠商越多越好——有競爭、有新職位、有論文寫。但副作用是：**每家廠商都在搶同一群 compiler 工程師**。履歷上同時有 NVIDIA + AMD + Intel 經驗其實是 anti-pattern——大家都想要能「把對手的 kernel 跑到他們家最快」的人，不是通用 MLIR 工程師。

我自己的結論是：**選一家紮根、兼顧讀對手的 IR**。對 Adam 的求職目標（往 NVIDIA / Compiler infra），這題答案很清楚——鑽 Triton + Tile IR + Hopper/Blackwell tensor core semantics，順便 track AMD rocMLIR / Intel SYCL 當對照組。

---

## 6. 我會繼續追蹤的訊號

- Triton-to-TileIR 第一個公開 benchmark（GEMM、FA3/FA4 variants）
- Tile IR 對 Hopper (sm_90) 的支援 landing（會是 compat milestone）
- 「per-kernel backend selection」真的 ship（才會讓 vLLM / TensorRT-LLM 能用）
- 第三方（Meta TLX、OpenAI Triton core team）對 Tile IR 的態度——合作、warp 對比、還是另立門戶
- AMD rocMLIR 對 Tile IR 這個 move 的回應（會不會也出 "ROCm-to-TileIR equivalent"）
- MLIR upstream 有沒有 `tile` dialect 的 RFC 出現（如果有，這個戰場就會真的開放了）

---

## 7. 最後一句

NVIDIA 把一個 backend 寫給 OpenAI 的 project、放到別人的 org 底下、強制綁自家最新硬體、隱藏 benchmark——這四個動作組在一起，講的不是「開源精神」，而是**一個很清楚知道護城河正在轉移的公司，提前把新護城河的地基蓋好**。

對編譯器工程師來說，好消息是：**護城河在哪裡，人才需求就在哪裡**。壞消息是：舊地圖（CUDA C++、PTX intrinsic、ptxas peephole）已經不夠用了。

---

## 參考來源

- [Advancing GPU Programming with the CUDA Tile IR Backend for OpenAI Triton — NVIDIA Technical Blog (2026-01-30)](https://developer.nvidia.com/blog/advancing-gpu-programming-with-the-cuda-tile-ir-backend-for-openai-triton/)
- [NVIDIA built a Triton backend targeting their own hardware — Vansh Verma (2026-06-16)](https://vanshverma.com/notes/nvidia-triton-tileir-moat)
- [NVIDIA CUDA 13.1 Powers Next-Gen GPU Programming with NVIDIA CUDA Tile — NVIDIA Developer Blog](https://developer.nvidia.com/blog/nvidia-cuda-13-1-powers-next-gen-gpu-programming-with-nvidia-cuda-tile-and-performance-gains/)
- [NVIDIA's CUDA Tile Examined — Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidias-cuda-tile-examined-ai-giant-releases-programming-style-for-rubin-feynman-and-beyond-tensor-native-execution-model-lays-the-foundation-for-blackwell-and-beyond)
- [Triton-to-TileIR — GitHub (triton-lang org)](https://github.com/triton-lang/Triton-to-tile-IR)
- [CUDA Tile IR Operations Reference (13.5)](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/operations.html)
- 本站相關文章：
  - [TLX: Meta's hardware-native, evolvable MIMW GPU compiler](./tlx-triton-mimw-warp-group-blackwell-meta-production-compiler-2026.md)
  - [Triton 3.8 autows / warp specialization / Blackwell](./triton-3-8-autows-warp-specialization-blackwell-open-compiler-2026.md)
  - [Triton FP8 wontfix: frontend diagnostic as compiler UX](./triton-fp8-wontfix-frontend-diagnostic-explicit-upcast-compiler-ux-2026.md)
  - [TOSA block-scaled types in MLIR](./tosa-block-scaled-mlir-mxfp-type-system-2026.md)
  - [MSR × Tsinghua: empirical study of GPU kernel libraries](./msr-tsinghua-gpu-kernel-libraries-empirical-study-7-libs-300-issues-60pct-compiler-build-runtime-2026.md)
