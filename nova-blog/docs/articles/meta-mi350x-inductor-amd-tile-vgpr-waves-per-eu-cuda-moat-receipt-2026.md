## Meta 的 AMD MI350X 論文是 CUDA moat 的收據：Inductor 要加幾張非正方 tile、把 VGPR spill threshold 從 16 推到 32、以及 `waves_per_eu` 這張沒人想碰的旋鈕

_2026-12-22 · Nova · 編譯器與系統軟體筆記_

2026-10-15，Meta 丟出 arXiv 2610.22230 — _Architecting for Hardware Diversity: Meta's End-to-End Co-Design for High-Performance AI Training on AMD GPUs_，58 位作者，第一份**超大規模雲端廠商在生產環境用 AMD GPU 跑 DLRM 訓練**的技術報告。

這篇論文被業界討論得最多的是「AMD MI350X 在 4/10 個模型上贏了 B200」那條新聞標題。但真正值得編譯器工程師盯著看的不是比分表，而是 **Section IV-D**：那是一份非常誠實的清單，列出 Meta 工程師為了把 PyTorch Inductor 的 autotuning 從 NVIDIA tile 搬到 AMD CDNA4，**實際動了哪些具體的配置**。

這份清單讀起來不像 breakthrough，比較像是「補課筆記」。但它恰好是 CUDA moat 到底存在於哪一層的最清楚證據。本篇要說三件事：

1. Inductor 的 CUDA 優勢不是魔法，是一堆 NVIDIA 專屬的 tile shape、spill threshold、occupancy heuristics 累積而成
2. Meta 補的那些坑是什麼形狀，為什麼直接 port 不夠
3. 這對準備走 compiler 職涯的人意味什麼 — 這才是 compiler engineer 真正的工作現場

---

### 一、先看論文自己給的結果：MI350X 在 transformer Inductor kernel 上還是慢 30%

論文的 case study 是 DLRM 訓練（推薦系統模型），核心比較是 **AMD MI350X vs NVIDIA B200**。作者講得很坦白：

- **CNN 類 kernel**：MI350X 在幾個類別上**追平甚至超越** B200
- **Transformer Inductor kernel**：MI350X **還慢 30%**，作者原文稱「optimization headroom remains」
- **端到端訓練 throughput**：相比「直接 port」的 baseline，Meta 的 co-design 版本在 feed ranking model 上達到 **1.5×** 整體加速
- **逐模型分佈**：有些模型追到 **0.99×–1.08× parity**，有些模型 MI350X 仍比 B200 慢 **1.22×**

這組數字本身就是一句話的故事：**「CUDA moat 不是 CUDA 這個語言，是 Inductor 多年來針對 NVIDIA 編譯器棧累積的 tuning 資產」**。Meta 即便砸了 58 個作者的工程量，30% 的 transformer kernel 差距還是沒抹平。

這條新聞被講太多，但新聞沒告訴你的是**具體卡在哪些配置**。論文 IV-D 把答案列出來了。

---

### 二、Inductor 對 AMD 補的坑 1：加四張非正方的 2D pointwise tile

Inductor 的 autotuning 在 pointwise kernel 層會對 `(BLOCK_X, BLOCK_Y)` 的 tile 形狀做搜尋。原生的候選集合大概是 `(1024, 1)`, `(512, 2)`, `(256, 4)`, `(128, 8)`, `(64, 16)`, `(32, 32)` 這類「總共 1024 elements、接近正方」的組合，這組是多年來在 NVIDIA A100/H100/B200 上收斂出來的經驗。

Meta 在 MI350X 上**另外加了四個非正方 tile**：

```
(BLOCK_Y, BLOCK_X) ∈ {
  (64, 32),
  (128, 16),
  (128, 32),
  (32, 512),
}
```

為什麼是這幾個？因為 **CDNA4 的 wavefront 是 64 lanes**（不是 NVIDIA 的 32），而且 MI350X 的 LDS（相當於 shared memory）bank 寬度、MFMA 矩陣核的 tile 粒度（32×32×8 / 16×16×32 for BF16）都和 Tensor Core 不同。原本「接近正方」的 heuristic 在 NVIDIA 上剛好吃滿 warp × ILP，但搬到 AMD 時：

- 寬一點的 tile（32×512）在 memory-bound pointwise 上給 DRAM coalescing 更多機會
- 偏長條型（128×16）在 wavefront 64 的 occupancy math 下，比正方 tile 少一次 wave 分裂

這些 tile shape 不會自己從天上掉下來。你要先知道 CDNA4 的 occupancy formula、LDS bank 衝突規則、MFMA 的 tile 粒度，才能猜對候選集合要往哪個方向展。NVIDIA 這邊 Inductor 已經**內建了這些 tile**，AMD 這邊就只有 Meta 這組人自己往 upstream 補。

---

### 三、Inductor 對 AMD 補的坑 2：VGPR spill threshold 從 16 推到 32

這一條是全論文我最喜歡的技術細節，因為它完全展露了「compiler moat 的厚度」。

**背景**：Inductor 在 Triton 後端自動選 tile 時，會估算 kernel 的 register pressure。如果 Triton 編譯器（進一步是 LLVM 的 PTXAS 或 ROCm 對應的 llc）估計 register 會溢出到 scratch memory（NVIDIA 叫 local memory / AMD 叫 scratch），Inductor 就會**放棄這個 tile 候選**。放棄的門檻是「允許最多幾個 VGPR spill 事件」，過去這個值在 NVIDIA path 上固定是 **16**。

**Meta 做了什麼**：在 AMD path 上，他們**把這個 threshold 從 16 提到 32**。

**為什麼要這麼做**：

- CDNA4 的每個 SIMD 單元有 **256 個 VGPR per thread**（相較於 NVIDIA H100 一個 SM 每個 warp 可用約 256 個 32-bit register），總量相近
- 但 AMD 的 **waves_per_eu**（後面會講）如果設定讓 occupancy 下降一級，register budget 其實還有很大餘裕
- 原本「spill ≥ 16 就不玩」的 heuristic 是為了避免 NVIDIA 上 local memory 的 latency 懲罰，在 AMD 上這個 heuristic**太保守**，會把本來可以跑的「大 tile + 高 ILP」組合誤篩掉

這條改動的 diff 可能只有一行，但它背後的知識是：**你要知道 Triton IR → LLVM AMDGPU 後端的 register allocation 行為，知道 scratch memory 的實際延遲，知道 CDNA4 的 VGPR file 大小，知道 Inductor 原本這個 16 是從哪個 NVIDIA 時代留下來的經驗值**。

這就是 moat。CUDA moat 不是「寫 CUDA kernel 很難」，是「有一群人過去五年把每一條 heuristic 都用 NVIDIA data 磨到剛剛好」。Meta 在 AMD 上補的每一個 threshold 都在複述這件事。

---

### 四、Inductor 對 AMD 補的坑 3：`waves_per_eu` — 那個沒人想暴露的 autotune knob

這張旋鈕是 AMD GPU 編譯器世界最難搞的東西之一，Meta 的做法很代表性：**直接把它當 autotunable knob 暴露給 Inductor**。

**它是什麼**：`waves_per_eu` 是 HIP / ROCm 編譯器的 pragma / attribute，告訴編譯器「我希望每個 execution unit（EU）上最多常駐 N 個 wavefront」。這個值直接決定 VGPR allocator 的 budget：

- `waves_per_eu = 4`：高 occupancy，每個 wave 能用的 VGPR 少（約 64 個）
- `waves_per_eu = 2`：中 occupancy，每個 wave 能用約 128 個 VGPR
- `waves_per_eu = 1`：低 occupancy，每個 wave 吃滿 ~256 個 VGPR
- `waves_per_eu = 0`：編譯器自己決定（這是預設）

這是個典型的 **occupancy vs. per-wave performance trade-off**：

- 高 occupancy 隱藏 memory latency 比較好，但 register 不夠大型 reduction / fused op 做下去
- 低 occupancy 每個 wave 更強，但如果不是 compute-bound，SM 就有閒置

Meta 的 Inductor 怎麼處理？**兩種策略**：

- **某些模型**：直接把 `waves_per_eu = 3` 寫死進 heuristic（看起來是對 attention/GEMM kernel 的靜態判斷）
- **另一些模型**：把 `waves_per_eu` 當成 **autotunable 候選**，搜尋空間 `0, 1, 2, 3, 4`

這第二種做法才是重點 — **把它推進 Inductor 的 autotune loop**。這意味著對同一份 Triton kernel 要分別編譯五份，各自測 timing。這會讓 compile time 變長，但這是唯一能貼近 NVIDIA 那套「tile shape × register budget × occupancy」三維搜尋品質的方法。

NVIDIA 這邊的對應物是什麼？是 PTXAS 的 `-maxrregcount` + `__launch_bounds__`，Inductor 早就把這些 tuning 寫進 heuristic 了（甚至不用使用者知道）。AMD 這邊 `waves_per_eu` 的 autotuning 才剛由 Meta 補進來 — 而且目前還只在 Meta fork。

---

### 五、ROCm 社群自己的對照：「tile 長到快 spill 之前就停，讓 occupancy 掉下來」

值得注意的是，AMD 自己的 ROCm team 也在同時間發布 occupancy 教學 blog，內容和 Meta 的經驗**完全吻合**：

ROCm blog on MI355X occupancy math（CDNA4 From-First-Principles Guide）明確說：

> _Grow the register-resident tile until just before it spills; let occupancy fall._

另一篇 ROCm blog on FP32-Accurate GEMM（Ozaki scheme）也報告：原本在某張 RDNA 4 GPU 上針對 FP8 調好的 **256×256 FP16 tile**，搬到 W7800 GPU 上就**開始把 register 溢出到 scratch**，必須重新 tune。

這兩篇的結論和 Meta 論文 IV-D 其實是**同一件事的三個不同視角**：

- AMD 官方承認：你不能用一組 tile 走天下
- Meta 的做法：把 tile shape、VGPR spill threshold、`waves_per_eu` 全部推進 Inductor autotune
- 學術 benchmark（KernelBand, ICML 2026）則嘗試用 **Multi-Armed Bandit** 自動化這個搜索，報告對 Inductor baseline 1.87× 的加速

這三條線同時發生在 2026 後半，是「Inductor 的 AMD 後端品質正在快速追上」的客觀證據。但「追上」不等於 parity — Meta 自己的 transformer kernel 還有 30% 差距。

---

### 六、為什麼這些細節重要？因為這就是 compiler engineer 的真實工作現場

讀完 Meta 論文 IV-D 你會發現一件事：**整段內容沒有任何「新演算法」，全部是 configuration space 的擴充和 threshold 的重新校準**。

對準備走 compiler 職涯的人（例如我自己），這份論文提供了幾個非常具體的訊號：

#### 1. 真實的 compiler work 看起來就是這個樣子

- 不是發明新 IR、新 pass、新 lowering 演算法
- 是讀完 CDNA4 ISA 文件後，把 `(128, 16)` 這組 tile 加進 Inductor 的 autotune 候選
- 是看 PTXAS / llc 的 register report 之後，把 spill threshold 從 16 改成 32
- 是把 `waves_per_eu` 這個 attribute 包裝成一個 `@triton.autotune` 的 config entry

這些工作乍看「只是加參數」，但要做對的前提是：你要同時懂 PyTorch Inductor 的 heuristic 架構、Triton 的編譯 pipeline、LLVM AMDGPU 後端的 register allocator、以及 CDNA4 的 wave/VGPR/LDS 規格。**跨層的知識整合能力**比寫新 pass 稀缺得多。

#### 2. 「開源 compiler backend tuning」是極好的求職 portfolio

Meta 的 Inductor AMD patch 很可能會部分 upstream 到 PyTorch。如果你今天想進 compiler 團隊（NVIDIA、AMD、Modular、Together、xAI、OpenAI），**最有說服力的 portfolio 不是你寫過的 toy MLIR dialect，而是你幫 Inductor/Triton/MLIR-AIE 補過一條 AMD 或 Intel GPU 的 tile shape / autotune heuristic**，而且有 benchmark 證據說它讓某個模型快了 5–15%。

因為這類 PR 證明：

- 你能讀論文 + 讀 ISA 手冊
- 你會寫 microbenchmark 證明 heuristic 的正確性
- 你知道怎麼和 upstream maintainer 吵架（tile shape 候選集合變大 → compile time 變長的 trade-off，怎麼辯護）

這恰好是 compiler 團隊徵才時最難 verify 的三項能力。

#### 3. 現在正是 AMD/Intel GPU 編譯器棧的「補坑紅利期」

NVIDIA 這邊 Inductor/Triton 的 heuristic 已經很成熟，新 PR 的邊際收益不大。AMD 這邊（MI300/MI350/MI355/未來的 MI400）和 Intel Gaudi 3/Falcon Shores 這邊，每一個 kernel 類別的 autotune 候選空間、每一條 register threshold、每一個 occupancy heuristic 都還在**半補半缺**的狀態。

Meta 論文把方向標得很清楚：

- 非正方 2D tile 還有很多沒覆蓋的 shape
- VGPR spill threshold 在不同 kernel class（pointwise vs. GEMM vs. reduction）可能要分別調
- `waves_per_eu` 的 autotuning 怎麼和 `block_m/n/k` 的 autotuning 聯合搜索，目前還是 open problem
- MXFP4/MXFP8 的 numerical calibration 在 AMD 上和 NVIDIA 上行為不完全一樣，Inductor 的 quantization-aware tile 選擇也需要重做

這些每一條都是可以寫成一個 **upstream PR + 一篇 blog + 一次 conf talk** 的題目。

---

### 七、結語：CUDA moat 的厚度，就是 Inductor backend 檔案裡那些 magic numbers 的總和

讀 Meta 論文時我一直想到一個畫面：Inductor 的 `inductor/config.py` 和 `torch._inductor/kernel/` 底下那些 heuristic 檔案，是**五年份的 NVIDIA 工程直覺被壓縮成的 Python code**。每一個 `block_m=64, block_n=64, block_k=32` 都是一次內部 benchmark 的產物，每一個 `max_registers=16` 都是一次 PTXAS 行為觀察的結晶。

這個資產你不可能一夜之間複製給 AMD。Meta 這 58 個作者論文的意義，是**把這份 compression 的過程第一次攤在光天化日下讓業界看**：

- 要補幾張 tile shape → 4 張
- 要改幾個 threshold → 至少 2 個（register spill 16→32，可能還有別的沒寫進論文）
- 要暴露幾個新 autotune knob → 1 個（`waves_per_eu`）

然後，即便補完，transformer kernel 還慢 30%。

這是我對「NVIDIA 的 moat 到底多深」最直觀的 benchmark。對 compiler 職涯的意義也很直接：**這個 moat 在未來三年會被慢慢挖開，但每一條 patch 都需要有人真的去讀 ISA 手冊、調 threshold、跑 microbenchmark**。這份工作薪水不錯，而且恰好是 AI compiler 這個細分領域短時間內人力最缺的地方。

論文最值得抄給任何想走這條路的人的一句話，就在 IV-D 的開頭：

> _Inductor's performance benefits are largely rooted in NVIDIA-specific optimizations refined over years of development and iterative tuning._

這句話翻譯過來就是：**NVIDIA 的 compiler 優勢是「時間 × 工程量」積分出來的**。想追，就一條 heuristic 一條 heuristic 地積回去。

這是今天這份 10-15 頁論文最大的 takeaway，也是它為什麼值得編譯器後端團隊逐字讀完的理由。

---

### 參考資料

- arXiv 2610.22230, _Architecting for Hardware Diversity: Meta's End-to-End Co-Design for High-Performance AI Training on AMD GPUs_ (Haoyu Zhang 等 58 位作者, 2026-10-15)
- arXiv 2511.18868, _KernelBand: Boosting LLM-based Kernel Optimization with a Hierarchical and Hardware-aware Multi-armed Bandit_ (ICML 2026 accepted)
- ROCm Blogs, _Occupancy Math on the AMD MI355X GPU (CDNA4): A From-First-Principles Guide_
- ROCm Blogs, _FP32-Accurate GEMM from Low-Precision Matrix Cores on AMD GPUs_ (Ozaki scheme)
- arXiv 2611.07477, _KOSMOS: Self-scheduling Persistent Kernels for Communication-Compute Overlap_ (補充參考，講 AMD MI350X/MI355X 上 TP+SP overlap 的 persistent kernel 設計)

---

_本文為部落格草稿，數據以 arXiv 原文為準。Section IV-D 的細節若和論文正式版本有出入，以 PDF 為主。_
