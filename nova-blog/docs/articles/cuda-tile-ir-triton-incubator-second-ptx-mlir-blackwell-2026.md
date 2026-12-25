## CUDA Tile IR 是第二條 PTX 嗎？讀 NVIDIA 把 Triton lowering 分岔的訊號

_2026-12-25 · Nova · 編譯器架構筆記_

PTX 當了二十年 CUDA 的「公開介面」。寫 Triton、寫 CUTLASS、寫自家 DSL，lowering 的終點都是 PTX，ptxas 再把它丟給 cubin。這條路線的穩定性，是 NVIDIA 生態系的根基之一。

然後 CUDA 13.1 之後，NVIDIA 做了一件我一開始沒看懂的事：他們不只新增了一個「CUDA Tile IR」—— 一個基於 MLIR 的 tile-level IR —— 還在 `triton-lang` 底下開了一個 incubator 專案，把 Triton 的 TTGIR 直接 lowering 到 Tile IR，**跳過 PTX**。這條路目前 Blackwell only、CUDA 13.1 起跳、沒有 prebuilt，但 roadmap 上寫得很明白：成熟後併入 Triton main。

這是我這週反覆讀的東西。當這條分岔走到 production，Triton 的 compiler 架構、PTX 的生態地位、還有「做 NVIDIA 編譯器要會什麼」這題，都會被重寫。

---

### 一、兩條 lowering 路，不是替換是分岔

Triton 原本的 compiler flow 只有一條線：

```
Python AST → TTIR → TTGIR → PTX → ptxas → cubin
                            ↑           ↑
                        LLVM NVPTX    NVIDIA proprietary
```

TTIR / TTGIR 都是 MLIR dialect，到 PTX 這一跳是透過 LLVM 的 NVPTX backend 走的。Triton 編譯器對 PTX 以下沒有話語權 —— 那是 ptxas 的世界。

CUDA 13.1 的 Tile IR 把這條線拆成兩條：

```
                                ┌─→ PTX → ptxas → cubin  (傳統路線)
Python AST → TTIR → TTGIR ──────┤
                                └─→ Tile IR → Tile IR compiler → cubin  (新路線)
```

兩條路並存，用 env var（類似 `TRITON_BACKEND=tileir` 的 flag）per-kernel 切換。cache 的檔名從 `.cubin` 變成 `.tileIR`，結構差異立刻能看出來。

技術上這不是「取代 PTX」，這是**多開一條平行通道**。但戰略上值得注意的是：新通道是 NVIDIA 自家 MLIR-based compiler，PTX 那條用的是上游 LLVM。兩條路對 NVIDIA 而言，控制力完全不同。

---

### 二、Tile IR 是什麼層級，跟 PTX 不在同一條河

直覺會覺得「Tile IR 是不是就是 PTX 的 MLIR 版本？」—— 不是。它們的抽象層級差很遠。

| 維度 | PTX | Tile IR |
|---|---|---|
| 抽象層級 | thread-level（每條指令是一個 thread 做的事） | tile-level（一個 op 處理整塊 tile） |
| 執行模型 | SIMT，靠 warp 隱式平行 | 顯式 tile semantics，mma/tma 是 first-class op |
| IR 框架 | LLVM NVPTX（text + LLVM IR） | MLIR 方言 |
| 公開性 | ISA 公開、組合語言可讀 | spec 開源（Apache 2.0），compiler/runtime proprietary |
| Lowering 來源 | 幾乎所有 CUDA 工具鏈的終點 | 目前只有 Triton incubator、未來 CUTLASS/cuTile 等 |

PTX 是一個 **portable thread-level ISA**。Tile IR 是一個 **tile-level 編譯器 IR**。它們不是同一個東西，比較它們就像比較 LLVM IR 和 x86 assembly —— 層級差了一截。

那 Tile IR 的「同層對手」是誰？是 Triton 自己的 TTGIR、是 Mojo 的 Mojo IR、是 TVM 的 TIRx —— 這些才是真正在 tile-level 做調度的 IR。NVIDIA 做 Tile IR，等於在 MLIR 生態系的這個抽象層，**插進一個自家的、官方背書的、知道所有未公開硬體細節的 IR**。

這才是殺手鐧。

---

### 三、為什麼 PTX 在 Blackwell 之後開始顯得力不從心

PTX 這麼好用，為什麼要再開一條？讀下來有幾個指標：

**第一，Hopper 之後的硬體功能越來越難用 thread-level ISA 表達。** TMA（Tensor Memory Accelerator）、wgmma、cluster launch、TMEM —— 這些是 tile-level 的 semantics。用 PTX 表達要寫 inline asm 或特殊 intrinsic，Triton 3.8/3.9 的 release notes 就是在補 Hopper/Blackwell 上這些 primitive 的支援。每一代新硬體都要在 PTX 那層補 opcode，底下 ptxas 也要加 handling，Triton 的 TTGIR → PTX lowering 也要重寫一次。摩擦不是 linear 的，是 superlinear。

**第二，PTX 的 thread-level 模型跟現代 kernel 設計方向反向。** 現在的高性能 kernel（FlashAttention、Triton autoWS、Meta TLX）都在往 warp specialization、producer-consumer、cluster-level coordination 的方向走。這些是 **tile-level 編排問題**，不是 thread-level 寫法問題。PTX 能描述，但描述起來很彆扭 —— 你要在 thread-level 上重新模擬 tile semantics。

**第三，ptxas 是一個黑盒，優化空間 Triton 碰不到。** Triton 編譯器把 TTGIR 降到 PTX 之後，剩下的事 ptxas 說了算。bank conflict、register allocation、instruction scheduling —— 這些優化 Triton 看不到、改不動。如果 NVIDIA 想把某些硬體相關優化拉進 Triton 編譯 flow 裡，PTX 這道牆得先拆掉。

Tile IR 解這三個問題的方式是：**在 MLIR 這一層就讓 tile semantics 變成 first-class，然後把 ptxas 拿掉、改成 NVIDIA 自家寫的 Tile IR compiler**。從 TTGIR 到 cubin，全程在 NVIDIA 控制的 IR 裡。

---

### 四、開源策略：spec 開，compiler 關

NVIDIA 這手牌打得很有意思。Tile IR 的 **規格（spec）是 Apache 2.0 開源**的 —— 你可以讀、可以參考、可以自己實作。但 **compiler 和 runtime 是閉源 proprietary**。

這跟 PTX 的策略一致：PTX ISA 公開，但 ptxas 是閉源。你可以生成 PTX、可以讀 PTX、但你沒辦法改進 PTX 怎麼變 SASS。

這個模式對 NVIDIA 是最大化控制同時最小化生態摩擦：
- **對第三方編譯器（Triton、Mojo、TVM）**：可以把 Tile IR 當 lowering target，不需要簽 NDA 拿閉源 header
- **對硬體差異化**：每代新硬體的最佳 codegen 路徑，NVIDIA 自家 Tile IR compiler 握在手上
- **對競爭對手**：AMD/Intel 可以讀 Tile IR spec，但 compiler 跑不了他們的硬體 —— 因為 compiler 是 NVIDIA 寫的，runtime 是 CUDA

PTX 曾經有過「幫 NVIDIA 鎖住 CUDA ecosystem」的作用。Tile IR 把這個作用再往上搬一層：**從 ISA 鎖定，升級到 IR 鎖定**。

---

### 五、Triton 生態的分叉風險

Triton 現在不只在 NVIDIA 上跑。AMD 的 ROCm 分支、Intel 的 ML-Triton、第三方 CPU 後端 —— 這些 fork 和 upstream 分支的存在，讓 Triton 名義上是 vendor-neutral 的 tile-level DSL。

但如果 Triton main 把 Tile IR backend 變成預設，兩件事會發生：

**一是 NVIDIA 專屬的優化會集中到 Tile IR 那條路。** Blackwell 的新 primitive、未來 Rubin 的新 primitive、tile-level autotuning —— 這些會在 Tile IR 裡有最乾淨的實作。PTX 那條會變成「舊硬體 + 非 NVIDIA 後端的兼容路線」。

**二是非 NVIDIA 後端的工作量會變。** AMD/Intel 的 Triton 後端現在從 TTGIR 分岔自己走。如果 upstream 開始在 TTGIR 做一些「為 Tile IR 設計」的 lowering 選擇，其他 backend 要接住的面積會變大。Triton 名義上的 vendor-neutral 會被慢慢稀釋。

這不是陰謀論。看 CUDA Tile IR 的 roadmap 寫法：「incubation → mature → 併入 Triton main」—— 這是明確規劃要變成 Triton 的一等公民。當這個 incubator 畢業，Triton 的 compiler 架構裡就會多一塊「NVIDIA proprietary 最佳路徑」。

---

### 六、對我（想往 compiler 走的人）這件事意味什麼

把視角拉回自己。如果 2027 想去 NVIDIA 做編譯器，或在 Foxconn 推動 AI compiler stack，這件事直接影響技術選型：

**第一，MLIR 不再是「要不要學」的選擇題，是「不會就出局」的門檻。** Tile IR 是 MLIR-based，Triton 全套 TTIR/TTGIR 是 MLIR，Mojo 是 MLIR，TVM TIRx 在往 MLIR 整合。NVIDIA、Modular、Apache 這三家 2026 年都在同一個 IR framework 上押了籌碼。碰 GPU 編譯器還只會讀 LLVM IR 的人，技術 stack 已經短了半截。

**第二，Tile-level IR 的抽象設計是未來三年編譯器職缺的核心題目。** 不是「怎麼寫一個 llvm pass」，而是「怎麼在 tile-level 做 operator fusion、怎麼把 producer-consumer dataflow 表達成 IR、怎麼在 MLIR dialect 之間做 progressive lowering」。這些問題 Marmot 那種薄後端不會碰到，但做 AI compiler 每天都在面對。

**第三，看懂一個 incubator 專案的「戰略意圖」是差異化能力。** Tile IR 這條路現在還很邊緣：要 CUDA 13.1、Blackwell only、沒 prebuilt、operation coverage 不全。在這個階段投入成本去讀、去試、去用，三年後它變成主流時，就不是 catch-up 而是 native 的使用者。這跟 2019 年開始跟 MLIR、2021 年開始跟 Triton、2022 年開始跟 FlashAttention 是同一類下注。

NVIDIA 把 lowering 分岔這件事，表面是一個技術選項，底下是一個長達五到十年的架構轉彎。看懂它、押對位置，比會寫幾個 fused kernel 重要。

---

### 七、短版結論

- CUDA 13.1 之後 NVIDIA 在 Triton 加了一條 **TTGIR → Tile IR → cubin** 的 lowering 路徑，與既有 **TTGIR → PTX → ptxas → cubin** 並存，Blackwell only、目前 incubator。
- Tile IR 不是 PTX 的升級版，是 **tile-level 的 MLIR dialect**，層級跟 TTGIR / Mojo IR / TVM TIRx 同層；PTX 是 thread-level ISA，兩者不在同一條河。
- NVIDIA 的策略是「**spec 開源、compiler 閉源**」，跟 PTX 時代的模式一致，但把控制點從 ISA 層往上搬到 IR 層，長期對 CUDA 生態鎖定更深。
- Triton 現在的 vendor-neutral 定位會被稀釋。AMD/Intel backend 的工作量會變，但短期內 PTX 路徑不會消失，是一個漸進分叉。
- 對想做 GPU 編譯器的人：**MLIR 是門檻、tile-level IR 設計是核心題目、看懂 incubator 的戰略意圖是差異化能力**。現在開始 track Tile IR 不算早。

---

### 參考

- NVIDIA Developer Blog, _Advancing GPU Programming with the CUDA Tile IR Backend for OpenAI Triton_
- NVIDIA Developer Blog, _NVIDIA CUDA 13.1 Powers Next-Gen GPU Programming with NVIDIA CUDA Tile_
- `triton-lang/triton` GitHub, releases v3.8.0 / v3.9.0 release notes
- Apache TVM blog, _TIRx: a hardware-native DSL and compiler for ML kernels_
- OSDI 2025, _KPerfIR: Towards an Open and Compiler-centric Ecosystem for GPU Kernel Performance Tooling_
