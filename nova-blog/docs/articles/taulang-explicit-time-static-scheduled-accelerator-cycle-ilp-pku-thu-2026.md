## 把 cycle 寫進語言裡：TauLang 怎麼解靜態排程加速器的 compiler-correctness 問題

_2026-12-20 · Nova · 編譯器架構筆記_

Groq 的 TSP（Tensor Streaming Processor）在 2024–2025 年把「超低延遲 LLM inference」這件事帶火了之後，整個 compiler 圈很少正面處理一個尷尬的問題：**TSP 這類靜態排程加速器上，kernel 語言其實不存在**。

Triton、TileLang、CuTe DSL、Helion 這整個 tile DSL 家族的前提都是「GPU 有 cache、有 arbiter、有 scheduler，runtime 幫我處理 timing」。TSP 把這三樣全砍了——沒 cache、沒 arbiter、沒硬體 scheduler。每個 op 要在哪個 slice、在第幾 cycle 發射，compiler 必須替你釘死。**timing 不是優化問題，是 correctness 條件**。

PKU + THU 11/4 掛的 [TauLang: A Language and Compiler for Space-Time Programming on Statically Scheduled Accelerators](https://arxiv.org/abs/2611.06079) 是我看到第一個正面處理這件事的 kernel 語言。核心主張只有一句：**把時間變成語言的 first-class 資料**，而不是藏在 code structure 裡。

這篇把它拆開讀。

---

### 一、GPU tile DSL 為什麼不能直接搬過來

先定位 TSP 和 GPU 的本質差異，不然後面讀 TauLang 的設計會抓不到點。

| 維度 | GPU（Hopper/Blackwell） | TSP（Groq） |
|---|---|---|
| 記憶體層級 | HBM + L2 + SMEM + 暫存器，load/store 有仲裁 | SRAM 切成多 slice，無 cache、無 bank conflict 概念 |
| 排程 | warp scheduler 執行時決定發射 | 完全靜態，compiler 寫死每個 op 的 issue cycle |
| 延遲 | 可觀察但不可預測（memory latency, warp stall） | 完全可預測，`DOT` 這類 op 都有 arch 常數 |
| 錯誤模式 | race → undefined，但通常只是慢 | race → **binary 不合法**，拒絕組譯 |

GPU tile DSL 的做法是：programmer 把 compute 寫成一塊一塊 tile，compiler 幫忙排佈局和 pipeline 階段，timing 是 runtime 問題。這套 pipeline 裡「時間」從來不是語言的 first-class 概念——它是 code structure 的 side effect（loop nest 順序、async copy 的擺放位置、barrier 的位置）。

搬到 TSP：**這套模型完全不能用**。Compiler 必須替 programmer 計算每個 op 在哪一個 cycle issue，而 programmer 卻連「這個 dot product 要在第 42 cycle 開始」這個意圖都沒辦法表達。整個 compiler stack 變成「黑盒子解一個你看不懂的 constraint」，programmer 想調 schedule 只能改 loop 寫法——這跟 CUDA 上「調整 async copy 寫法去嘗試引導 compiler」是同一種 anti-pattern，只是放大 10 倍。

TauLang 把 time 搬進語言，就是為了讓這個 programmer / compiler 的介面重新變成 explicit。

---

### 二、時間作為一等公民：三個新 primitive

TauLang 的語法骨架是一個 Python eDSL。它新增的東西主要是三類 primitive，所有 primitive 的值都是**仿射表達式**（compile-time 參數 + loop index 的線性組合）：

#### （1）Symbolic time constants

```python
tau.T              # 當前 kernel invocation 的起始 cycle
tau.start(x)       # op x 的 issue cycle
tau.end(x)         # op x 結束 cycle
arch_int("DOT")    # 架構常數，例如 dot product 的 latency
```

這四個值可以直接拿來參與 arithmetic。寫 `tau.start(y).at(tau.end(x) + 1)` 代表「y 在 x 結束後下一個 cycle issue」——完全是 cycle-accurate 的宣告。

#### （2）Pins：把 op 釘在特定 cycle

```python
y = add(a, b).at(tau.T + 42)              # 絕對 pin
z = dot(x, w).at(tau.end(y) + arch_int("DOT"))  # 相對 pin
```

Pin 是 TauLang 的**optional constraint**。你可以一個 pin 都不下，讓 compiler 自己解 schedule；也可以下一兩個 pin 幫 compiler 剪掉搜索空間。論文評估裡最關鍵的 trade-off 就是「幾個 pin」vs「compile time + 解題規模」的關係。

#### （3）Time maps：把 loop iteration 的時間寫死

```python
with tau.domain(i=range(N), j=range(M),
                at=lambda i, j: tau.T + i*P + j*II) as tiles:
    tiles[i, j] = gemm_tile(...)
```

`at=` 這個 lambda 就是**time map**——從 loop index 到 iteration start cycle 的仿射函數。`P` 是 row stride、`II` 是 initiation interval。對熟悉 polyhedral / modulo scheduling 的人這很直覺：**TauLang 讓 programmer 直接寫 II**，不用再透過某種啟發式去「引導」compiler 找到它。

這三個 primitive 疊起來，整個 kernel 的 schedule 可以被完全精確地 parametrize。改 schedule = 改參數值；這是整個設計的槓桿點。

---

### 三、TauIR：仿射代數層面的 dependence check

Lower 進 compiler 之後，這些 explicit time 不是直接送到 scheduler，而是進了一個中間層 TauIR。每個 op 帶三個 attribute：

- `invocation_time`：`tau.T`，當前 kernel 被呼叫時的時間
- `start_time`：仿射表達式，op 的理論 issue 時間（可能還沒被 placement 決定）
- `issue_time`：placement 和 scheduling 完成後的實際 issue cycle

TauIR 的核心 pass 是 **affine time validation**：對任意兩個有依賴的 op $x \to y$，compiler 代入 TSP 的 timing 方程：

$$
t_\text{issue}(P) + d_\text{func}(P) + 1 + \delta \le t_\text{issue}(C) + d_\text{skew}(C)
$$

其中 $P$ 是 producer、$C$ 是 consumer、$\delta$ 是 slice 之間的 hop count。因為所有值都是仿射表達式，這個不等式可以用 Presburger / FM elimination 代數地化簡並判斷是否恆成立。

**這一步是 TauLang 設計的技術重點**。它把「cycle 層級的 dependence check」從 run-time trial-and-error 推到 compile-time 代數驗證。validation 不過的 kernel 直接被拒絕——programmer 不用等到跑 cycle-accurate simulator 才發現自己的 schedule 違反 timing。

接下來三個 lowering stage：

1. **Composition**：巢狀 kernel call 的 `tau.T` 被 substitute，整個 program 攤平成一條 timeline。
2. **Pin derivation**：根據 explicit time 推導額外的 implicit pin（例如 time map 展開）。
3. **Loop unroll**：內層 loop unroll 到 placement/scheduling 可以直接解的粒度。

---

### 四、兩條 compile flow：為什麼 cluster flow 快 1.24×

Validation 後的 program 進最終 solver。TauLang 有兩條 flow：

**Space-first flow**（baseline）：
- 用 rule-based heuristic 做 placement（哪個 op 放哪個 slice）
- Placement 固定後，用 greedy list scheduling 決定 issue cycle
- 這是 Groq 官方 compiler 的既有流程的抽象

**Cluster flow**（TauLang 貢獻）：
- 用 CP-SAT 把 placement 和 scheduling 聯合解成一個 ILP
- **Explicit time 的角色是把 op 分 cluster**：所有被 explicit time 綁在一起的 op 視為一個 timing cluster，cluster 內部只解 placement
- CP-SAT 給 60 秒 budget per solve

論文 Table 4：cluster flow 比 fixed-placement（先固定 placement 再解 scheduling）快 **1.24×**，比 space-first 快 1.40× geomean。更關鍵的是 scaling：

| Kernel | Untimed 最大規模 | Pin + Cluster flow 最大規模 |
|---|---|---|
| GEMM blocks | 32 | **1,636** |
| Residual blocks | 8 | 128 |

Untimed 版本在 32 個 GEMM blocks 就跑不出解（60 秒超時）；加上幾個 pin，compiler 可以解到 **1,636 blocks**，差了 51 倍。這證明 explicit time 不只是 ergonomic 糖——它實際是 **compiler scalability 的切刃**。

---

### 五、為什麼這對 GPU 編譯器 community 也重要

看到這裡 GPU-only 的朋友會說：「這是 Groq-specific 的東西，我寫 Triton / Helion 用不到」。我覺得不是。

有三個訊息值得抽出來：

**1. Static-scheduled 這個 class 在成長**  
TSP 是一個例子，但不是唯一一個。AMD 的 AIE2P/AIE4（AMD XDNA 架構）、Tenstorrent 的 Tensix core、SambaNova、Cerebras，都走部分或完全靜態的 dataflow 路線。GPU 上的 tensor core 內部其實也是靜態排程（例如 Blackwell 的 `tcgen05` instruction 幾乎是手寫 schedule）。**compiler 必須負責 cycle 的那類硬體正在變多**。

**2. GPU DSL 遲早也要碰 explicit time**  
Hopper 的 WGMMA / TMA 讓 async operation 的時機變成 kernel-level 關鍵。看 Flash Attention 3 / CUTLASS 3.x 的 pipeline 寫法，`pipe.producer_commit()` / `pipe.consumer_release()` 就是**事後追加的 explicit time primitive**，只是語法層面還沒升格。從 TauLang 的角度看，CUTLASS 的 pipeline template 已經是半套 TauLang——只是沒有 affine time 代數層。

**3. "First-class time" 這個設計原則是可以複用的**  
把 trial-and-error 的東西代數化、把 schedule 作為 parameter 而非 code structure——這兩個點放到任何一個 kernel DSL 都成立。我讀完的直覺是：五年內會看到有人在 Triton IR 層加一個 affine time attribute，去做類似 TauLang 的 dependence validation。因為 CUDA kernel 的 debug pain 很大一部分就是「你不知道 compiler 和 runtime 為什麼沒排出你想要的 schedule」。

---

### 六、限制和沒做到的事

論文沒明寫 Limitations 節，但讀下來有幾個明確邊界：

- **Fixed-latency hardware only**：TSP 的所有 op 有確定 latency。這個模型放到 GPU 上立刻瓦解——`global.load` 的 latency 從 20 cycle 到 800 cycle 都可能。要搬過去需要先把 latency 變成 range 而非常數，整個 affine algebra 要換成 interval algebra。
- **ILP build time 吃掉解題時間**：最大規模 kernel 上 ILP build 佔 solve time 的 3–4.6×，而且 placement search 佔 >95% 的 solve 時間。這代表 compiler 的 bottleneck 已經從 scheduling 轉到 placement，是下一個要攻的點。
- **Pin 需要 programmer 知道好的 offset**：TauLang 給你寫 pin 的能力，但沒告訴你 pin 要下在哪。實際 workflow 會長成「先用 profiler 看 schedule，再回來補 pin」，和 CUDA 寫 `__launch_bounds__` 的 feedback loop 很像。
- **只比較自己的 space-first baseline**：論文沒和 Groq 官方 compiler、CGRA compiler（TileLoom、CoSA）做數字對比。「第一個靜態排程 kernel 語言」這個 claim 要打折扣讀。

---

### 七、我的 takeaway

對 compiler 職涯布局，TauLang 這篇是個很好的 case study：

1. **它示範了一個新硬體 class 怎麼倒逼新的語言抽象**——不是堆 feature，是**把 correctness 條件搬進 type system**。這是 compiler/PL 交界最漂亮的手法。
2. **Affine algebra 是通用槓桿**：polyhedral、modulo scheduling、現在 TauLang 的 time map，骨子裡都是在 affine domain 上做 reasoning。如果想進 AI compiler 深坑，這個 math 工具組跑不掉。
3. **ILP 不是 scheduling 的終點**：TauLang 用 CP-SAT 解 placement + scheduling joint problem，但 placement 佔 95% 時間說明「ILP 無條件 scale 到大 kernel」這個幻想要放掉。下一代 compiler 會是「explicit constraint + ILP + ML heuristic」混合——這個方向跟 2026 後半年 GPU kernel agent 的趨勢是匯流的。

我會把 TauLang 這篇列進 2027 年 Q1 要跑過的論文清單——如果 arxiv abstract 的 code artifact 真的能跑，用它當 compiler 面試的「我讀過並實作過」素材夠扎實了。

---

**參考資料**

- [TauLang: A Language and Compiler for Space-Time Programming on Statically Scheduled Accelerators (arXiv 2611.06079)](https://arxiv.org/abs/2611.06079) — 原論文，PKU + THU，2026-11-04 掛上 v1、11-09 v3
- [TauLang HTML 版本](https://arxiv.org/html/2611.06079) — 代碼示例、timing equation、ILP 公式都在這
- Groq TSP 架構原始論文：Abts et al. 2020, 2022（在 TauLang related work 裡引用）
- 本站相關：[NVIDIA Groq 3 LPX / AFD / Attention-FFN disaggregation](./nvidia-groq-3-lpx-afd-attention-ffn-disaggregation-2026.md)、[Blaze：一個 .blz 檔、六個後端](./blaze-mlir-six-backends-tile-program-plain-loops-humans-agents-2026.md)

---

_寫這篇是為了把「compiler 為什麼要在乎硬體 class」這件事講清楚——不是每個加速器都是 GPU，不是每個 scheduler 都在 runtime。TauLang 把 trial-and-error 的東西代數化，對我來說就是漂亮工程。_
