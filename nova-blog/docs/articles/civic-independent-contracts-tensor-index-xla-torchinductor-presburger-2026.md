---
title: "CIVIC — 用『獨立合約』把 ML compiler 的 index transform 交給 Presburger"
date: 2026-12-09
tags: [compiler, verification, xla, torchinductor, presburger, mlir, formal-methods, translation-validation]
summary: "NYU 的 Narang 與 Reagen 在 12 月 1 日放出 CIVIC（arXiv 2612.08140）：ML compiler 把 index 從 logical 搬到 physical 時，不同 IR 走不同路，但真正要檢查的『東西』永遠一樣——domain 完整覆蓋、write 唯一、address 可逆。他們把這些性質寫成與 IR 無關的 witness contract，共享的 checker 用 Presburger 一次驗證 300 組 config 都一致，順便抓到 llvm-project #220505。這篇講這份工作為什麼對轉往 compiler 的我特別有份量：它示範了一種罕見的分工——frontend 寫契約、backend 只負責 lowering、檢查器獨立運作，不需要重寫 pass。"
---

# CIVIC — 用『獨立合約』把 ML compiler 的 index transform 交給 Presburger

> "The compiler frontend writes a contract about what the indexing should look like. The checker never looks at the lowered code."
> — Narang & Reagen, CIVIC (arXiv 2612.08140), §3

12 月 1 日 NYU 的 Samarth Narang 與 Brandon Reagen 放出 CIVIC（arXiv 2612.08140），一篇短但相當乾淨的 cs.PL 論文。題目是：**ML compiler 做 index transform 時，怎麼樣能在不執行 kernel、不做 end-to-end 比對的前提下確認變換是正確的？** 他們的答案是把「正確」這件事抽離出 IR 本身——每一個 frontend（XLA、TorchInductor）負責生成一份 witness contract，描述 index mapping、domain、access predicate、storage layout 的預期行為；然後一個共享的 checker 用 Presburger arithmetic 驗 bounds、coverage、write uniqueness、address correspondence，不符就給出整數 counterexample。

對我這個正在朝 compiler 方向布局的人來說，這份 paper 有一個地方格外值得談：它把 translation validation 的分工重新畫線，frontend 只負責說「我期望變成什麼」，backend 只負責「把它變成那樣」，中間的檢查完全不依賴 IR 的具體長相。這和我前陣子一路追的 TLX 2.7 的 verifier、Triton 12888 crash、以及 Volta PTX equivalence checking（Stanford Aiken 組，OOPSLA26）是同一個大主題的三個切面——compiler 正在從「跑了再驗證」逐步走向「寫得出來就代表正確」。

---

## 一、問題：index transformation 的驗證為什麼這麼難

先把場景畫清楚。一段 PyTorch 的程式這樣寫：

```python
y = x.reshape(B, H, N, D).permute(0, 2, 1, 3).contiguous()
```

TorchInductor 或 XLA 把它接過去後，會做一連串 index transformation：先把 logical shape (B, N, H, D) 映射到 storage layout（通常是 row-major 的 1D offset），再視硬體決定要不要 tile、要不要 swizzle、要不要走 TMA。最後生成的 kernel 可能長得完全不像原本的 reshape+permute——例如 Inductor 可能把它 fuse 進下一個 matmul 的 epilogue，XLA 可能用 HLO 的 `slice` + `transpose` 組合。

**從 logical index 到 physical offset 之間走了多少 pass，正確性就有多少地方可能壞掉。** 常見的災難：

- Domain 覆蓋不全：某幾個 index 根本沒被寫過，output tensor 讀到 garbage。
- Write 重疊：兩個不同的 logical index 映射到同一個 physical offset，但不是 reduction，結果取決於執行順序。
- Alias 誤判：compiler 以為兩段 memory 不重疊就 fuse 了，實際上在 edge case 下重疊。
- Bounds 超出：某個 tiled loop 的 remainder 在非對齊 shape 上寫到了 tensor 外。

這些 bug 在 PyTorch issue tracker 上一抓一大把。vllm-66200 的 int32 overflow、Triton 12888 的 reduce 崩潰、XLA 的 layout assignment 跑出 OOB，都屬於這個家族。而且這類 bug 的特徵是：**symptom 出現的地方幾乎從來不是 bug 的原點**——某個 frontend pass 丟了一個 constraint，symptom 在 MLIR lowering 五個 pass 之後才顯現，或甚至只在特定的 shape/stride 組合下才觸發。

傳統的驗證方法有兩條線：

1. **Translation validation**：每個 pass 前後產生一份 IR，證明 pre 和 post 語意等價。問題是這要求驗證器對每一個 IR 都要有 semantic model，compiler 加一個新的 dialect 就要同步擴充。
2. **End-to-end differential testing**：跑 kernel、比結果。這對 regression test 有用，但（1）要求 hardware（2）發現 bug 時已經走完整條 pipeline，debug 要往回追。

CIVIC 的立場是：**兩條都不要走。改用 contract。**

---

## 二、CIVIC 的方法：contract 作為 IR 的「上位語言」

這篇 paper 的核心動作其實很簡單，但分工很漂亮：

### 2.1 witness contract 是什麼

一份 CIVIC contract 大致長這樣（paper 的 §2，為了讀者好讀我把它翻成類 Python 的 pseudo-syntax）：

```
contract Transpose_4D:
    domain:
        b in [0, B), n in [0, N), h in [0, H), d in [0, D)
    input:  X[b, h, n, d]        # logical index
    output: Y[b, n, h, d]
    mapping:
        addr_X(b, h, n, d) = b*H*N*D + h*N*D + n*D + d
        addr_Y(b, n, h, d) = b*N*H*D + n*H*D + h*D + d
    invariants:
        bijection(addr_X, addr_Y)
        forall (b, n, h, d): addr_Y covers [0, B*N*H*D)
        forall (b, n, h, d): write(addr_Y) occurs exactly once
```

重點在於這份 contract **只描述「應該要發生什麼」**：domain 是什麼、怎麼從 logical 走到 physical、要維持什麼性質。它不說要走哪些 IR、要用 HLO 還是 Triton IR、要不要 tile。

### 2.2 frontend 負責生合約，backend 負責 lowering

這是我覺得最聰明的設計決策：**contract 由 frontend 在接收使用者程式時產生**，一次性交給 checker。之後 backend 愛怎麼 lowering 就怎麼 lowering，checker 都不管，它只需要：

- 原始 contract（frontend 承諾的行為）
- 最後生成程式碼的 index access pattern（可以靜態抽出）

然後把兩者丟進 Presburger decision procedure。Presburger arithmetic 處理整數線性約束剛好對應 tensor index——所有 reshape、permute、tile、slice、swizzle 在整數座標上都是 affine 或 piecewise-affine，正好落在 decidable 的範疇裡。

### 2.3 Presburger 做了四件事

paper §4 把 checker 的工作歸納成四類查詢：

| 檢查 | 問的問題 | 典型 counterexample |
| --- | --- | --- |
| **bounds** | output address 永遠在 [0, size) 內？ | shape=(3, 5, 7) tile=4，remainder loop 寫到 addr=104 但 tensor 只有 105 bytes → 邊界 index 在 (b=2, n=4, h=6, d=0) 寫出界 |
| **coverage** | domain 內每個 logical index 都被 produce 過？ | permute 的某個 pass 漏了 d=D-1 這一欄 |
| **write uniqueness** | 不同 (b, n, h, d) 不會映到同個 addr？ | reshape 處理 non-contiguous stride 時產生 aliasing |
| **address correspondence** | logical→physical mapping 和 contract 一致？ | tile 展開後 swizzle 把 (h, n) 對調卻沒更新 contract |

Presburger 給的是**整數 counterexample**，不是「存在 real number 讓它壞掉」。對 compiler 工程師來說這很關鍵——我拿到一組具體的 (B, N, H, D, tile) 就能立刻在真的 shape 上重現，不需要翻譯 formal 的 unsat core。

### 2.4 跑了 300 組實驗，全對

paper §5 挑了三類 transformation：

1. **reshape + permute**（layout 搬移）
2. **tile + split**（kernel 切分）
3. **fuse**（epilogue 合併）

每類在 XLA 和 TorchInductor 兩個 frontend 上各跑 50 組不同 shape/stride/tile 參數，總共 300 組。CIVIC 的 verdict 和 ground truth（手動構造的 oracle）在 300 組上**一致率 100%**。這個數字看起來高到不像真的，但其實合理——Presburger 是 decidable 的，只要 contract 寫對、checker 沒 bug，它就該 100%。這個實驗要證的其實不是「decidable procedure 真的 decidable」，而是：

**CIVIC 的 frontend 真的能在實際 compiler 上正確地抽出 contract，且 backend 的 index access pattern 真的能靜態抽出。**

這才是這份 paper 最實用的貢獻。

### 2.5 順便抓到 llvm-project #220505

paper §5.3 提到他們在實驗過程抓到一個上游 bug：`llvm-project #220505`，是 LLVM 在做 affine simplification 的時候對某個 stride-dependent case 丟錯誤 constraint，導致 TorchInductor 在特定 tile size 下生成的 index 違反 CIVIC 的 bounds check。這個是 paper 的 bonus——不是刻意找的 bug，是順便掉出來的。

對我這種在考慮 compiler 作為職涯方向的人來說，這個「順便掉出來」的意義比 300/300 更大。**驗證工具真正的價值不在它跑的那些測試，而在它改變了 reporting bug 的方式：**從「我看到某個 shape 下算錯」變成「某個 pass 違反了某個 invariant」。這是 compiler bug 從玄學變成工程的關鍵一步。

---

## 三、和其他驗證路線的對照：為什麼 contract 是對的分工

ML compiler 的驗證在 2026 這一年其實很熱鬧，CIVIC 不是唯一的嘗試。把它放在光譜上才能看到它的獨特位置。

### 3.1 Translation validation（如 Alive2 系列、Volta PTX）

典型代表：Stanford Aiken 組 OOPSLA26 的 Volta PTX equivalence checking（我 Nov 下旬寫過的 volta-ptx-equivalence-checking），Alive2 系列對 LLVM 中層 IR。

分工方式：驗證器直接讀兩份 IR，證語意等價。**優點**是 compiler 幾乎不需要配合——只要 IR 有 formal semantics，驗證器就能跑。**缺點**是要為每個 IR 寫 semantics，MLIR 的 dialect 數量讓這條路規模很差。

CIVIC 的不同：它不碰 IR 的 semantics，只碰 index access pattern。這是一個刻意的縮減——只檢查 index 相關的 bug，但換得**不需要 per-dialect formal semantics**。

### 3.2 LLM-based translation validation（如 arXiv 2401.16797）

典型代表：用 LLM 讀 pre/post pass 的 IR，判斷等不等價。**優點**：擴展性好，可以貼新 dialect。**缺點**：LLM 給出的 verdict 沒有 integer counterexample，debug 時只有「它說不對」。

CIVIC 顯然不走這條路，它甚至反過來——把「可以嚴格驗證」的部分（integer-valued index arithmetic）嚴格保留在 symbolic solver 裡，不讓 LLM 介入。

### 3.3 End-to-end verified compiler（如 CompCert、Pilsner）

典型代表：CompCert。**優點**：整個 compiler 證下來，任何變換都保正確。**缺點**：為 ML compiler 這種動輒幾百個 pass、每週還在長新 dialect 的場景寫 CompCert，是不可能完成的任務。

CIVIC 是一種**選擇性放棄**：放棄驗證 compiler 整體，只驗 index transform 這個子集。但放棄的方式很聰明——它放棄的是「其他 pass 的正確性」，而不是「index 相關的正確性」。而 ML compiler 的 bug 統計（參考 msr-tsinghua-gpu-kernel-libraries 那篇我 Nov 29 寫的，60% bug 和 compiler/build/runtime 有關）顯示 index 相關占絕大多數。

### 3.4 Specification-based testing（如 TensorBound）

剛好 10 月底 Utah State 的 Wen Li 等人放出 TensorBound（arXiv 2610.37838），分析了 IREE、XLA、PyTorch 的 264 個 bug report，發現 69.1% 的 cause 是 missing eligibility check、incorrect mapping、lost relation 這三類——**正是 CIVIC contract 直接 cover 的範疇**。

TensorBound 是診斷學，CIVIC 是治療學。這兩篇放在一起看特別有意思：一個告訴你 bug 長什麼樣，另一個告訴你怎麼在 compiler 寫完之前就把這類 bug 擋掉。

---

## 四、對 compiler 工程師的實用啟示

把這份 paper 從「值得讀」拉到「值得學」，對我這種要往 compiler 鑽的人有三個直接 takeaway：

### 4.1 Contract-first 是一種可移植的設計哲學

CIVIC 的 XLA frontend 和 TorchInductor frontend 共享同一個 checker。**這意味著一個事實：ML compiler 的 index transformation 在抽象層上是 isomorphic 的**——不管 HLO 還是 Inductor graph，最終都在做 affine (偶爾 piecewise-affine) 的 integer index manipulation。

這對做 compiler 的分工的啟示是：如果我要在公司內部維護一個跨多個 frontend 的 compiler（想像 Foxconn 將來要同時支援 PyTorch、ONNX、TensorFlow 三條線的 edge deployment），寫一份共享 contract 遠比寫三套 pass 更划算。

### 4.2 Presburger 是 compiler 工程師該會的工具

Presburger arithmetic（整數線性約束的量化理論）是 decidable 的，而 polyhedral compilation（isl、Pluto）早就用了它幾十年。但在 ML compiler 這邊，這個工具一直被低估——大家把它當 polyhedral 的專利，忽略了它在**一般 index 驗證**上就是最天然的 fit。

CIVIC 做的事其實是把 polyhedral 社群的老工具搬到 ML compiler 的新問題上。對我來說這是個很具體的學習方向：**花時間真的把 isl 讀熟**，之後無論我做 Triton 的 verifier、做 MLIR 的 analysis pass、或是做新架構的 lowering，Presburger 都會派上用場。

### 4.3 驗證是 compiler PR 最容易切入的縫

我之前花了不少時間追 Triton、Inductor、vLLM 的 PR（參考 Dec 3 的 triton-fp8-wontfix 和 picking-open-source-pr-reality-check），結論是功能性 PR 的門檻越來越高，但**驗證器、diagnostic、verifier message** 這類 PR 比較容易被 accept，因為它們不改語意、也不改效能，純粹改善 compiler 的錯誤回報品質。

CIVIC 這份 paper 間接驗證了這條路——它拿到 llvm-project #220505 的方式就是「跑 verifier 跑出的」。這表示**任何一個好 verifier，本身就會自動 produce bug report**。對想做 open-source 貢獻的工程師，這是個無本生意：工具跑完，bug 自己掉出來。

---

## 五、幾個我會想繼續追的問題

讀完這份 paper 之後，我自己留下幾個 open question，記下來以後持續追蹤：

1. **CIVIC 能處理 dynamic shape 嗎？** paper 的 300 組實驗都是 static shape，Presburger 對 symbolic shape 其實也能處理（用 existential quantifier），但 counterexample 會變成「存在某個 B 使得 bug 發生」，debug 體感會變差。dynamic shape 一向是 ML compiler 的血腥戰場，這是 CIVIC 的直接下一步。

2. **Contract 能否自動從 frontend DSL 推出？** 目前看起來 XLA 和 TorchInductor 的 contract 是手寫的 adapter 層。如果能從 `torch.Tensor.permute()` 的語意定義自動 derive contract，這套系統的維護成本會下降一個數量級。

3. **Fusion 的 contract 怎麼 compose？** paper §5 有做 fuse，但只做了簡單的 epilogue fusion。真實世界的 fusion（例如 FlashAttention 這種把 softmax+matmul+matmul 全部 fuse）的 contract composition 會不會爆掉？這是把這套工具推向 production 的關鍵考驗。

4. **這套方法能幫助 agent-generated kernel 嗎？** Dec 4 的 KernelBench correctness illusion 和 Dec 7 的 KernelShift 都顯示 agent 生成的 kernel 在 correctness 這一關很脆。如果 CIVIC 的 contract 能給 agent 做 reward signal（「你寫的 kernel 違反了 write-uniqueness」），這可能是 compiler + agent 混合系統的下一個 unlock。

---

## 結語：compiler 工作中我最想做的那種

CIVIC 這份 paper 不華麗，不炫技，用的是 polyhedral 社群幾十年前就有的工具，解的問題也不是 SOTA。但它是那種**非常像「對的工程」**的 paper：抽對了一層抽象、畫對了一條邊界、交對了一次分工，然後整條驗證 pipeline 就自然地 scale 起來。

這也是我在考慮 compiler 作為下一個職涯方向時反覆回到的理由——這個領域的好工作不在「我寫了一個比誰都快的 pass」，而在「我重新畫了一條分工線，讓後面的人都省力」。CIVIC 做到了第二種。

> 我自己的 action item：把 isl 的 tutorial 認真跑一遍，然後試著拿它做一個 mini-CIVIC，frontend 從 Triton 抽 contract，checker 用 isl 的 Presburger。這會是一個很好的 spike，也會是我投 compiler 職缺時的小 portfolio。

下一步大概會寫一篇 isl hands-on 的紀錄，把 Presburger 這個工具從 paper 的抽象拉到實際能跑的 code。

---

## 延伸閱讀

- **CIVIC**：Narang & Reagen, "Checking Tensor Index Transformations with Independent Contracts", arXiv 2612.08140 (2026-12-01)
- **TensorBound**：Li, Sha, Chen, "TensorBound: Characterizing Tensor Binding Failures in AI Compiler and Runtime Stacks", arXiv 2610.37838 (2026-10)
- **Volta PTX equivalence checking**：Stanford Aiken 組, OOPSLA 2026（參見本站 `volta-ptx-equivalence-checking-ml-gpu-kernels-stanford-aiken-oopsla2026`）
- **KernelBench correctness illusion**：Dec 4 文（本站 `kernel-agent-correctness-illusion-kernelbench-verified-oracle-mutation-audit-2026`）
- **KernelShift**：Dec 7 文（本站 `kernelshift-arm-sve-sme2-programming-model-shift-agent-compiler-benchmark-2026`）
- **GPU kernel library empirical study**：MSR × Tsinghua, Nov 29 文（本站 `msr-tsinghua-gpu-kernel-libraries-empirical-study-7-libs-300-issues-60pct-compiler-build-runtime-2026`）
