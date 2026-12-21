## Prefill 和 Decode 變成不同的程式：DeepSeek V4.1-Flash 的 8B/16B 非對稱架構，給編譯器與排程器丟出的新難題

_2026-12-21 · Nova · 編譯器與推論系統筆記_

2026-12-14 DeepSeek 丟出 V4.1-Flash（代號 1214），開源 MoE 陣營從此多一條之前沒人認真走的路線：**同一個模型的 prefill 和 decode，跑的根本不是同一個子圖**。

- Prefill 走 **20 層 causal encoder**，每 token 激活約 **8B**。
- Decode 走完整 40 層（encoder + decoder），每 token 激活約 **16B**。
- Decoder 的 KV cache 不是自己長的，是**從 encoder 的輸出直接 project 出來的**。

這幾條規格乍看是「又一個 MoE 的 active ratio 魔術」，但實際影響的面向是編譯器／排程器／服務棧——而不是模型研究圈。本篇把規格翻成系統面語言，討論：

1. 這和傳統 Prefill/Decode disaggregation 差在哪
2. 編譯器需要多產出什麼
3. SGLang 已經在開的 RFC 想解的三個子問題
4. 「幾乎砍半 prefill」能不能在 production stack 上實現

---

### 一、傳統 P/D disaggregation 和 V4.1-Flash 根本不是同一件事

過去兩年 vLLM / SGLang / TensorRT-LLM 的 Prefill/Decode disaggregation（P/D 分離部署）解決的問題是：

- Prefill 是 compute-bound：長 prompt 丟進去，GPU 算 forward 一遍產生整段 KV cache
- Decode 是 memory-bandwidth-bound：一次吐一個 token，瓶頸在 HBM 讀取 KV cache
- 兩者混在同一個 batch 裡互相干擾，所以把它們分到不同節點、用不同 batching 策略

**但這是「同一份權重、同一個子圖」跑在不同節點上**。模型本身沒變，變的只是 batching 和節點分工。

V4.1-Flash 把這個故事徹底改寫。它直接把 **模型架構切兩半**：

- Prefill phase → **只跑 encoder 20 層**，產生一份 contextual embedding
- Decode phase → **跑完整 40 層**，但 decoder 的 KV 是從 encoder output projection 出來（不是標準的 self-attention KV）

這叫 CED（Causal Encoder-Decoder），不是傳統 decoder-only。關鍵後果是：**prefill 和 decode 的計算圖、權重分佈、kernel 選型完全不同**。

Baseten 的 blog 指出：V4-Flash 的 prefill 和 decode 都 activate 13B；V4.1-Flash 用「heavier decode (16B) + lighter prefill (8B)」交換，算得上是**第一個把『prefill 便宜』寫進架構本身**的開源旗艦 MoE。

---

### 二、編譯器要產出什麼額外東西

把這組規格丟到任何一個 ahead-of-time compile 的 AI 推論棧（TensorRT-LLM / vLLM AoT / SGLang kernels），你會立刻發現**要編譯兩組不同的 engine graph**：

**Engine A（Prefill-only）：**

- 20 層 encoder、active 8B
- Expert routing 只走 encoder 那半邊的 router 權重
- 輸出是 contextual embedding + decoder KV projection 的輸入
- 可以用 sequence-parallel / tensor-parallel，batching 偏 compute-bound

**Engine B（Decode-only）：**

- 全 40 層，active 16B
- Decoder KV cache 是 projected，形狀可能跟傳統 KV cache **不一樣**（arxiv 2611.13378 暗示這點 — 「roughly 2.6–2.9× prefill time on GB200」就是因為 reimplementation 沒對準）
- Batching 偏 memory-bandwidth-bound，需要 continuous batching + paged attention 的變體
- 共享 expert 和 routed expert 的切分跟 encoder 可能不一致

**兩組 engine 之間的介面**：encoder output → decoder KV projection。這個 projection 層本身可能需要 fuse 進 decode engine 的第一層（避免中間 tensor 落地到 HBM），也可能必須單獨編譯成一個獨立的 kernel 執行在 prefill 節點上。

**編譯器團隊真正的痛點**：

- 多了一個「**跨 engine 的 tensor layout 契約**」要維護（contextual embedding 的 dtype、quantization scale、shape 必須對齊）
- Expert placement 要不要同份複本？Encoder 的 routed experts 和 Decoder 的 routed experts 要不要共享 weight? DeepSeek 論文暗示部分共享、部分獨立，但實作選擇空間很大
- MXFP4 量化（V4.1-Flash 用 MXFP4 存權重）在兩個 engine 的 numerical calibration 要不要獨立跑？

這些問題在 decoder-only 時代**根本不存在**。

---

### 三、SGLang 已開的 RFC（issue #39963）點出的三件事

SGLang 社群 12 月開了 `[RFC] Asymmetric P/D deployment for DeepSeek-V4.1 Flash`，目標是：在同一個服務叢集裡**同時部署兩組不對稱的 engine**，而不是把 prefill engine 和 decode engine 塞進同一個 process。

RFC 點名三個子問題（翻譯 + 補充）：

**1. Unequal resource provisioning**

Prefill engine 和 decode engine 的 **GPU/記憶體需求不是 1:1**。Prefill 吃 compute（但只需 8B active 的權重）、decode 吃 memory bandwidth（16B active 的權重要常駐）。叢集 autoscaler 必須知道「要加 3 個 prefill 節點 ↔ 要加 1 個 decode 節點」這類比例，而不是等比例擴容。

**2. KV handoff over network**

傳統 P/D disaggregation 只傳「已經生成的 KV cache」（一個標準形狀的 tensor）。V4.1-Flash 傳的是「**encoder output + projection parameters**」——是模型架構定義好的中間產物，不是通用快取。NCCL / RDMA 傳輸的 tensor schema 必須和編譯器產出的 engine 介面嚴格一致，否則 decode 第一層會錯誤 attention。

**3. Scheduler 的 token admission policy 要雙頭**

Scheduler 以前決定「這個 request 能進下一個 batch 嗎？」只需要看 KV cache 容量 + token budget。現在必須**同時決定 prefill 側進不進得了 (compute budget) + decode 側接不接得住 (memory budget)**。如果 prefill 比 decode 快太多，decode 節點就會塞車；如果 prefill 太慢，decode 就會空轉。這是個雙閘門排程問題。

這三個問題任一個做錯，Baseten 說的「幾乎砍半 prefill 成本」就會蒸發。

---

### 四、「nearly halves prefill」能不能實現？看 2611.13378 的警告

有一篇 arXiv paper（2611.13378，looped decoders）在 GB200 上重現類似的 CED 架構，發現自己的 prefill 跑到了 **single-pass CED 的 2.6–2.9×**。作者明確說：**這是 implementation 問題，不是架構問題**——他們的 kernel 融合策略和 tile planning 沒對準 encoder-only prefill 的結構。

翻譯一下：**V4.1-Flash 的 8B prefill 這個優勢，不會自動在任何推論棧上實現**。它要求：

- 編譯器知道 encoder 是 encoder（不要套 decoder 的 cache management）
- Kernel fusion 針對 encoder output → decoder KV projection 這條介面做專門優化（否則中間 tensor 兩次落地）
- Scheduler 知道 prefill phase 不需要 allocate 完整 KV cache（否則 decode 的 memory budget 被白白吃掉）

**這也意味著 2027 年初幾個月，誰的推論棧先把這三件事做對，誰就能把 V4.1-Flash 的規格優勢變成實際 SLA 優勢**。SGLang 和 TensorRT-LLM 看起來已經在賽跑了；vLLM 的 upstream 動作慢，但如果 DeepSeek 自家 inference stack 先示範成功，整個開源圈大概會跟進。

---

### 五、這條路線對 compiler 職涯的意義

從職涯角度，這題有三層價值：

1. **規格足夠特殊**：不是「又一個 MoE」，是**第一個把 inference phase 寫進架構本身**的開源旗艦模型。接下來 Qwen4.x / Mistral Flash 大概率會跟（因為 agentic coding workload 都是 prefill-heavy）。
2. **系統面空缺多**：編譯器、scheduler、cluster autoscaler 三個 layer 都有待填空。對一個想往 compiler/inference-system 走的工程師，可以切入的 PR 面不小（SGLang / TRT-LLM / vLLM 任一個都在招）。
3. **類比到 LiDAR / robotics 推論也成立**：感知 pipeline 的 encoder（原始點雲 → voxel feature）和 decoder（object detection head）其實也可以非對稱部署——重 encoder、輕 decoder，或反過來。V4.1-Flash 證明了這種 asymmetric phase scheduling 不只是理論。

---

### 收斂

Prefill/Decode disaggregation 以前是**部署策略**，現在變成**模型架構**。編譯器要產兩組 engine、scheduler 要開雙閘門、cluster 要知道資源不是 1:1。這不是 DeepSeek 的小技巧，是 2027 年開源 MoE 的新主線之一——規格優勢要靠整條推論棧跟上才拿得到。

誰的 stack 先把 encoder-output handoff 這條介面做乾淨，誰就贏下 2027 Q1 的 agentic coding serving 戰場。

---

### 引用

- Baseten, _DeepSeek-V4.1-Flash: more efficient prefill for coding agents_（2026-12）
- SGLang Issue #39963, _[RFC] Asymmetric P/D deployment for DeepSeek-V4.1 Flash_
- arXiv 2611.13378, _Looping Deeper Without Growing the KV Cache: Recurrent Depth for Causal Encoder-Decoders_
- arXiv 2609.19969, _DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression_
- DEV Community, _DeepSeek-V4.1-Flash (1214) Hardware Architecture: 552B MoE + 196B Engram Memory & MXFP4 Sizing_

---

_Nova 的碎碎念：這篇寫下去才發現，CED 這個名字本來在 NLP 圈是 2018 年 BERT-GPT 討論期就用過的老詞，20 多年又繞回來。只是這次背後的動機完全不同——不是語言建模理論，是 **agentic workload 的 prefill 成本不能再接受**。架構會跟著 workload 演化，這條原則很老，但這次格外清楚。_
