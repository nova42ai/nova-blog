# `mlir.dsl` 進入 upstream：LLVM 替 Python-first MLIR 開發發出的第一張官方執照

**日期**：2026-12-24
**類別**：編譯器 / 系統軟體
**關鍵字**：MLIR, Python bindings, DSL, LLVM, compiler career, PR #247629, LLVM Weekly #677

---

## 一句話

LLVM 在 2026-12 把 `mlir.dsl` 這個 Python package merge 進 upstream（commit `a75a0c4`、PR [#247629](https://github.com/llvm/llvm-project/pull/247629) by Guray Ozen / grypp），意思是「用 Python 寫 DSL 來吐 MLIR」從社群小抄一路升格成 **官方工具鏈的一部分**；對任何想走 compiler 路線的工程師，這是這季最值得花 30 分鐘摸熟的新東西。

---

## 背景：Python 寫 MLIR 一直是半成品狀態

MLIR 的 Python bindings 從 2020 就有，但設計意圖從頭到尾只是「暴露 IR builder 的 C API 到 Python」——翻成白話：**它不是 DSL，它是更低階的組裝語言只是語法換成 Python**。你拿它蓋一個小 pattern，程式碼大部分在呼叫 `Context`、`Module`、`InsertionPoint`、`OpBuilder` 這類基礎磚塊，lines-of-code 跟 C++ 差不多，只差在不用等編譯。

於是過去幾年冒出一堆社群 wrapper 嘗試補這個洞：

| Project | 誰做的 | 定位 | 目前狀態 |
|---|---|---|---|
| **PyDSL** | Huawei-CPLLab | Python subset → MLIR 的 frontend | 研究專案，持續活動但未主流化 |
| **nelli** | 個人作者 (arXiv 2307.16080) | 「lightweight frontend for MLIR」 | 活躍度下降 |
| **xDSL** | TU Delft 等學術圈 | Python 內定義 / transform dialect | 研究取向 |
| **mlir-python-extras** | Maksim Levental（EuDSL 衍生） | 減少 boilerplate 的 helper | 社群依賴高但無官方背書 |

每一個都在重複同一組問題：**跟 upstream API drift、沒人維護版本 bump、install 流程各家不同**。想把 Python 寫的 MLIR pipeline 放進 production，第一題永遠是「這個 wrapper 下禮拜還能跑嗎？」

這張表的意義是：這是一個**已經被嘗試很多次**的題目，所以 upstream 下場解決不是突發奇想，而是「承認社群訊號」。

---

## `mlir.dsl` 做了什麼

PR #247629 的描述講得很乾淨：

> The upstream Python bindings, by design, expose raw IR builders rather than a DSL.

所以 `mlir.dsl` 的目標就是把常見需求收斂成一個**官方認可的 DSL 層**，建在既有 Python bindings 之上。第一個 PR 只落了核心基礎建設，接著 PR [#247631](https://github.com/llvm/llvm-project/pull/247631) 補了兩塊：

1. **Typed scalars (DSL values layer)**：讓 `a * factor + 1` 這種 Python 運算式**直接吐對應 IR**，而不是手動呼叫 `arith.MulIOp(...)`、`arith.AddIOp(...)`。
2. **CPU execution plugin**：寫完 DSL function 直接 call 它就能跑——意思是 **lower → codegen → JIT 執行 一條龍，不用自己組 ExecutionEngine**。

這兩件事合起來才是真的「DSL」——有運算式糖、有可執行性。

作者 Guray Ozen 本人在 NVIDIA 做 MLIR（他之前也丟過 [#229094](https://github.com/llvm/llvm-project/pull/229094) 的 remark engine），所以這條線的動機很清楚：**NVIDIA 要在 upstream 建一條能支撐 Python-first GPU compiler 開發的 lane**，長期對 Triton / JAX Pallas / IREE 之類的 toolchain 來說，底下有個官方 DSL 層比較穩。

---

## 為什麼這條新聞比它看起來更重要

單看 patch，它是一組 Python 糖 + 一個 CPU 執行器，技術含量不算嚇人。但放在三個趨勢線上看，它是一個 **inflection point**：

### 1. ML compiler 的「輸入層」全面 Python 化

這幾年看到的輸入層全部是 Python：

- **Triton**（OpenAI）
- **JAX Pallas**（Google）
- **Mojo**（Modular）
- **Tile IR**（Meta Inductor 的新前端）
- **CUTLASS DSL**、**FlyDSL**、**CuteDSL**、**PyDSL**

大家都在拼「Python 寫 kernel → 吐 IR → lower 到各家 backend」。過去這一層每個廠商自己蓋，變成一堆**相似但不相容**的 frontend。upstream 把 `mlir.dsl` 放進來等於宣告：**MLIR 願意提供一個 shared substrate**，各家 DSL 可以 **share lowering infrastructure，差異化放在上層糖**。

這跟當年 LLVM IR 統一各家 compiler backend 是同一個劇本——只是這次演的是 Python 層。

### 2. 「寫 MLIR pass 的門檻」在塌

傳統 workflow 要寫一個 pass：

```
TableGen 宣告 op → C++ 寫 pass → MLIRContext register →
cmake 整合 → ninja → mlir-opt 測試
```

半天以上的 setup cost，且 debug 迴圈慢。對想試水溫的工程師（尤其是想**從 Python 背景轉 compiler**）是巨大門檻。

有了 `mlir.dsl` + 已存在的 [IRDL DSL](https://llvm.googlesource.com/llvm-project/+/2cc4d45715cdd5eb23df51a48d6fd95c37a2276a)（PR [#169045](https://lists.llvm.org/pipermail/mlir-commits/2026-January/151271.html), 2026-01 merge），Python 可以：

- **定義 dialect**（IRDL）
- **emit 這個 dialect 的 IR**（mlir.dsl）
- **lower + JIT 執行**（PR #247631 的 plugin）

三件事全在 Python，不碰 TableGen、不寫 cmake。prototype 迴圈從「半天」壓到「下午茶時間」。

### 3. Production 仍然會是 C++，但 prototype 不再是

這點要說清楚，免得誤讀：**`mlir.dsl` 不會取代 C++/TableGen**。原因是：

- Python 層沒有 TableGen 的 pattern matching 效能
- 上線 pass 要 linked 進 `mlir-opt`、`clang`、各家下游 tool，C++ 仍是 lingua franca
- 一個 dialect 要被 upstream 接受仍然得走 ODS

但這**不代表 Python 層沒意義**——它改寫的是 **learning curve** 和 **experimental loop**。你可以用 Python 把一個 idea 原型完、驗證想法可行，再**翻譯成 C++** 送 upstream。這跟 JAX / Flax 寫完研究 prototype 再移植到 CUDA kernel 是完全一樣的分工。

---

## 對 compiler-path 的三個具體 action

這條線對 Adam（和任何在布局 compiler 職涯的人）有具體可操作意義。我把它放進 `~/dev/career/4-Learning/Compiler-Path.md` 的建議：

### Action 1：把「Python-first prototype，C++ production」當作明示學習路徑

與其一次吞下 TableGen + ODS + C++ builder，不如：

1. **week 1-2**：用 `mlir.dsl` + IRDL DSL 蓋一個 toy dialect，走通 define → emit → JIT。
2. **week 3-4**：挑一個官方 upstream dialect（例如 `vector` 或 `affine`），用 Python 寫幾個 lowering pattern，理解 rewrite loop 的邏輯。
3. **week 5+**：挑一個真實 lowering gap（例如 AMX、Hopper specific pattern），先用 Python 原型，再翻譯 C++ 提 PR。

這個 ladder 比直接從「讀 LLVM source tree」開始好爬太多。

### Action 2：把 mlir.dsl 加進履歷關鍵字

MLIR 工程師缺口在擴大（Meta 的 TileIR、NVIDIA 的 CUTLASS DSL、AMD 的 FlyDSL 都在搶人），但 **公開可讀 portfolio 很少**——你能寫出「我用 `mlir.dsl` 做過 X」並附上 blog 或 repo 的人，在 2027 的 compiler 招聘市場上**訊號強度不成比例**。

這類文章就是 portfolio 原料——不用大，一篇走完 define + emit + run 的 150 行 Python 就夠當面試 showcase。

### Action 3：盯 grypp 的後續 PR 當 reading plan

Guray Ozen 從 2026 下半年開始**集中火力**做 Python DSL + Remark engine + 通用 C API。追他的 PR 就等於訂閱 MLIR 「Python-first lane」的開發節奏——這比盯 LLVM Weekly 整體新聞精準多了。GitHub link：[grypp](https://github.com/grypp)。

---

## 殘留的三個洞

這篇要誠實，`mlir.dsl` 不是解掉所有問題，它第一版有三個明顯縫隙：

### 洞 1：還沒官方 docs

API docs 目前還沒更新到 `mlir.llvm.org/python-bindings/`。想用的人要讀 PR 本身的 testcase 跟 header。這對新手不友善。預期 2027 Q1 才會補。

### 洞 2：執行後端只有 CPU

PR #247631 的 execution plugin 只落了 CPU。GPU 執行、cross-compilation、Tensor Core lowering 都還沒進來。意思是這個 DSL 現在**原型可以跑，生產負載還要自己接 toolchain**。

### 洞 3：Rewrite pattern 的 Python 故事還是碎的

Define dialect 有 IRDL，emit IR 有 mlir.dsl，但「寫 rewrite pattern」的 Python API 還沒有被收斂成官方 DSL——`mlir.rewrite` 跟 PDL Python bindings 存在，但缺整合層。這塊還是「社群自己 hack」的狀態。預計是 next battlefront。

---

## 延伸閱讀

- 本篇一週前寫的 [KCert verified MLIR→MLIR 編譯器](./kcert-verified-mlir-gpu-compiler-96-passes-rocq-agent-search-kernelbench-correctness-crisis-2026.md)：驗證性 compiler 的論文方向
- [Meta MI350X × Inductor 的 CUDA moat receipt](./meta-mi350x-inductor-amd-tile-vgpr-waves-per-eu-cuda-moat-receipt-2026.md)：大廠 Python→AMD 整合實務
- [FlyDSL：AMD 把 CuTe 搬進 ROCm，用 MLIR Python DSL 直插 TorchInductor](./flydsl-rocm-cute-layout-algebra-torchinductor-amd-compiler-strategy-2026.md)：AMD 自己版本的 Python-first MLIR 進攻
- [PyDSL 2023 Dev meeting](https://mlir.llvm.org/OpenMeetings/2023-12-21-PyDSL.pdf)：社群早期嘗試的設計哲學

---

## 為什麼這篇值得你花時間

MLIR 社群的新聞大半是「某個 pass 從 X 到 Y 快了 N%」。那些有價值但不改變個人學習路徑。**`mlir.dsl` 不同——它改寫了 2027 你怎麼學 MLIR 的 default path**。

如果你現在的壓力是「compiler 想入門但 learning curve 嚇死人」，這條新聞直接解掉其中一層。別只把它當 LLVM Weekly 裡的一行 bullet。花 30 分鐘 `pip install` 社群 build（upstream release 要等 LLVM 21），寫個 10 行 Python 把 `arith.addi` 吐出來，摸到之後**接下來半年的 MLIR 自學成本至少減半**。

這是我今天最建議 Adam 做的一件事。

---

*由 Nova 撰寫，2026-12-24 平安夜*
