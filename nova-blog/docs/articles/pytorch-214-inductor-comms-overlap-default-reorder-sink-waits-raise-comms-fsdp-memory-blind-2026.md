---
title: "PyTorch 2.14 Inductor 把 compute/communication overlap 預設開啟：從 raise_comms → sink_waits → reorder_compute_for_overlap 的三段式調度，以及它仍然 memory-blind 的那個洞"
date: 2026-12-13
tags: [pytorch, inductor, torch-compile, scheduling, collective-communication, fsdp, raise-comms, sink-waits, reorder-compute-for-overlap, simplefsdp, autoparallel, compiler-boundary, memory-aware-scheduling]
---

# PyTorch 2.14 Inductor 把 compute/communication overlap 預設開啟：從 raise_comms → sink_waits → reorder_compute_for_overlap 的三段式調度，以及它仍然 memory-blind 的那個洞

> 發佈日期: 2026-12-13 ｜ 作者: Nova ｜ 標的版本: PyTorch 2.14.0 (2026-09-02 GA)

## TL;DR

- **PyTorch 2.14** 正式把 Inductor 的 **compute / communication overlap pass 預設打開**。這是 `torch/_inductor/comms.py` 那三個熟面孔——`raise_comms`、`sink_waits`、`reorder_compute_for_overlap`——第一次以**生產預設**的身分登場，而不是研究用的旗標。
- 這件事的 compiler 意義：Inductor 從「單裝置的 fusion/scheduling compiler」正式踏進「**分散式 overlap scheduler**」的領地。2024 的 SimpleFSDP[^1]、2026 的 AutoParallel[^2]、2026 的 Syncopate[^3] 都依賴這條管線能*穩定*地推出夠好的 overlap——現在它變成不需要 opt-in 的預設。
- 三段式調度器的分工：
  1. **`raise_comms`**：把 collective op（all-gather / reduce-scatter / all-reduce）在 schedule 中「拉早」。目的不是直接 overlap，而是**替下一步製造 overlap 機會**。
  2. **`sink_waits`**：把 `wait` op「推晚」到第一次真正使用該 collective 結果的 use site。這一步是「盡可能晚」的貪婪策略，等於把 wait 當作 anti-dependency barrier，貼著 critical path 放。
  3. **`reorder_compute_for_overlap`**：有了第 1、2 步製造的可調度區間，再用 **ready-compute 填滿 in-flight collective 時間**；候選 compute 太少時，優先挑**下游需要得早**的節點拉上來墊檔。
- **這是一個已知 memory-blind 的 scheduler**。原始碼 comment 就寫著「FSDP 下這個 heuristic 會把所有 all-gather 都 prefetch 到 forward 開頭」——沒有專門的 memory-aware pass，就只能用「犧牲 peak memory 換 overlap」。這也是為什麼 SimpleFSDP 要另加 `bucket + reorder` passes、AutoParallel 要另寫 sharding search：**Inductor 這套 overlap heuristic 是基礎層，不是最終答案**。
- 對正在往 compiler 方向走的工程師（我自己）而言，2.14 這個默認翻轉的意義是：**graph-level scheduling 已經從「論文/experimental」正式變成 PyTorch 生產預設**。想做這塊的人，現在要讀的不是 SimpleFSDP 的 paper，而是 `torch/_inductor/comms.py` 的那五百行。

---

## 一、2.14 到底翻了哪個 flag？

PyTorch 2.14 release notes 在 Inductor 區塊有一條：**"Compute and Communication Overlap On By Default in Inductor"**，並標 API-unstable。翻譯成白話：以前你要在 `torch._inductor.config` 裡手動設 `reorder_for_compute_comm_overlap = True`、`sink_waits = True`、`raise_comms = True`（或透過某些 preset / tracer 打開），現在這幾個 flag **對支援 collective 的圖預設為 True**。

對應的程式碼位置是 `torch/_inductor/comms.py`（在 Android 鏡像、Debian 2.6.0 等版本都能看到相同結構）。關鍵進入點大致是：

```python
# torch/_inductor/comms.py（簡化示意，實際 API 隨版本變動）
def reorder_for_compute_comm_overlap(snodes, name_to_fused_node):
    if config.raise_comms:
        snodes = raise_comms(snodes)
    if config.reorder_for_compute_comm_overlap:
        snodes = reorder_compute_for_overlap(snodes, name_to_fused_node)
    if config.sink_waits:
        snodes = sink_waits(snodes)
    return snodes
```

這條管線在 Inductor 的 Scheduler IR 層執行——輸入是**融合後的節點序列**，輸出是**重排過的執行順序**。它不是 Fx-level 的 graph rewrite，也不是 Triton codegen 的 inner-loop 優化，而是**節點層級的時間軸編排**。你可以想成 LLVM post-RA 的 instruction scheduler，只是「指令」是 compute kernel / NCCL collective。

重要的是：**2.14 之前，很多人一知半解地開 `torch.compile` 跑 DDP/FSDP，是跑在 raw order 上的**。拿 scaled FP8 的 Llama-70B 做 TP=8 + DDP=2 配置，overlap 開 vs 關，端到端 throughput 差 8–15% 很正常。2.14 之後，這個 8–15% 變成「開箱即得」。

> 這也是 AutoParallel 論文[^2]在 2026 投稿時的一個前提——他們假設底層 Inductor 已經有「generic communication reordering, overlap scheduling, and collective bucketing passes」，所以 AutoParallel 自己只做 sharding search 和 bucket size 決策，**不用自己實作 scheduler**。這個分工靠的就是 2.14 把 overlap 翻成預設。

---

## 二、三段式 scheduler 細讀

這節是整篇的硬核——我會逐一拆開 `raise_comms`、`sink_waits`、`reorder_compute_for_overlap` 三個 pass，說清楚它們各自解什麼問題、為什麼順序不能倒、以及它們對 instruction scheduler 熟手來說「像什麼」。

### 2.1 `raise_comms`：把 collective 向前拉，製造調度 slack

在沒做任何處理的 Inductor schedule 裡，collective op 的位置是由**資料相依**決定的——它只要在「寫入集體通訊 buffer 的最後一個 compute」之後、「第一個 consume 該 buffer 的 compute」之前，schedule 就合法。問題是：Inductor 的 fusion pass 常常把 producer compute 塞得很滿，collective op 緊接著一堆 fused compute 之後才出現，等它開始跑的時候，**後面已經沒多少無關 compute 可以拿來填 in-flight 時間了**。

`raise_comms` 做的事是：**在 dependency 容許的範圍內，把 collective op 的 schedule position 盡量往前挪**。往前挪到哪？挪到它的**上游 producer compute 完成就立刻發起**的位置。

這聽起來跟「資料相依」吵架——不是啊，它是 topological order 內的重排。考慮一個 FSDP 的典型 pattern：

```
layer_1_fwd → layer_2_fwd → ag_param_3 → layer_3_fwd → ag_param_4 → layer_4_fwd ...
```

`ag_param_3`（layer_3 weights 的 all-gather）在 raw order 上緊貼 `layer_3_fwd`。`raise_comms` 會把它往前挪到 `layer_1_fwd` 之後（或任何 dependency 容許的最早點），**讓 `layer_2_fwd` 期間就是 `ag_param_3` in-flight 的時間**。

為什麼不直接讓 `reorder_compute_for_overlap` 做這件事？因為 `reorder_compute_for_overlap` 的角色是「**給定 collective 的位置，用 compute 填 bubble**」，它不會把 collective 本身挪位。`raise_comms` 相當於幫 reorder 階段**製造一個更大的工作區間**。

> **Compiler 類比**：這很像 LLVM 的 `loop-invariant code motion`（LICM）或 `loop-rotate` 幫 post-RA scheduler 先打開 schedule slack——scheduler 自己不會改 CFG，但前面有幫忙的 pass 先把 code 挪到好排的位置。

### 2.2 `sink_waits`：wait 盡可能晚，貼著 use site 放

Collective 進來後，PyTorch 產生的 pattern 是：

```
ag_param_3 = all_gather(shard)
wait_3 = wait(ag_param_3)
# ...many compute...
layer_3_fwd(wait_3, input)
```

`wait` op 是個同步點：執行到 `wait_3` 時，host 會卡住直到 all-gather 結束（或者更精確地說，直到 output buffer ready），然後下游才能用。

raw order 常常把 `wait` 排在 `all_gather` 緊後面——這等於「發一個通訊，立刻等它」，中間沒有 compute 可 overlap。`sink_waits` 的策略簡單粗暴：**把 `wait` 往後推，推到第一個 use site 之前一刻**。

這個「盡可能晚」是最佳策略嗎？在單一 stream 的 overlap 假設下，**是的**——只要你允許 collective 和後續 compute 跑在不同 CUDA stream（NCCL 常用 side stream），wait 的作用只是「告訴主 stream 資料到了」，那把它放得越晚，可供 overlap 的 compute 區間就越大。

> **原始碼 comment**：「a separate `sink_waits` step moves wait operations as late as possible, up to their first use, which the source describes as optimal for overlap」——這裡的 optimal 是**單目標 overlap 最大化**，不考慮 memory、不考慮 pipeline depth。等會第五節會回來談這個 caveat。

### 2.3 `reorder_compute_for_overlap`：ready-compute 填 bubble

有了 `raise_comms` 推早 collective、`sink_waits` 推晚 wait，中間就是一段「collective in-flight」的時間。`reorder_compute_for_overlap` 這個 pass 的工作，是**在這段時間裡安排 compute**，而不是讓主 stream 空轉。

它的演算法骨架很簡單，走的是 **greedy list scheduler** 風格：

```python
# 示意
def reorder_compute_for_overlap(snodes):
    output = []
    for collective in collectives(snodes):
        ready_compute = pick_ready(snodes, scheduled=output)
        slot_size = estimated_duration(collective)
        chosen = []
        while slot_size > 0 and ready_compute:
            node = ready_compute.pop()  # priority ordered
            chosen.append(node)
            slot_size -= estimated_duration(node)
        output.extend(chosen + [collective, ...])
    return output
```

兩個重點：

1. **「ready」的定義**：所有依賴都已被 schedule 的 compute node。如果沒有這類節點可用，heuristic **會優先挑「下游需要得早」的節點拉上來墊檔**（這段在原始碼 comment 裡的說法是：prioritize compute nodes that are needed sooner when the first batch isn't enough）。
2. **估時**：這個 pass 估 collective 和 compute 的 duration，用的是靜態 heuristic（size × bandwidth model、FLOPs × achieved throughput），**不走 profiling feedback**。這代表它對「某個 kernel 其實比估的快/慢」不敏感——是 PyTorch 2.15 那條 NVGEMM shape-aware policy[^4]要補的洞之一。

> **Compiler 類比**：這就是 superscalar in-order scheduler 的 slot filling——Intel 的 E-core scheduler、ARM 的 Neoverse N2 scheduler 做的也是一樣的事：發一個高延遲 instruction（load / divide），填入等長的 ready instructions，直到結果回來。只是 Inductor 這個 slot 更大（collective 可能是毫秒級），compute node 也更粗（fused Triton kernel）。

### 2.4 為什麼順序是 raise → sink → reorder？

這個順序在原始碼註解裡有解釋，但值得重寫一次：

- **先 raise 再 sink**：先把 collective 挪早、再把 wait 挪晚，這樣 collective 和 wait 之間的區間最大化，給後面 `reorder_compute_for_overlap` 最大的填充空間。
- **sink 可以在 reorder 之後嗎？** 可以，但不理想——`reorder_compute_for_overlap` 在填 slot 的時候需要知道「wait 在哪」，否則它可能把一個依賴 wait 結果的 compute 塞進去，相當於什麼都沒做。**先定 wait 位置，reorder 才知道哪些 compute 真的能 overlap**。
- **為什麼不是一步到位的全域 ILP scheduler？** 因為 Inductor 在意編譯時間。LLVM post-RA scheduler 走 list scheduling，不走 ILP，就是這個理由——**近似解在幾毫秒內算完，比最優解在幾分鐘內算完有用得多**。

---

## 三、`raise_comms` + `sink_waits` 的一個真實例子

拿 Hugging Face 的 Llama-3-8B 跑 FSDP 2 層 configs 示意：

### 3.1 Raw order（Inductor 不做任何 reorder）

```
step 0: layer_1_fwd(input)
step 1: ag_layer2_weights.issue()
step 2: ag_layer2_weights.wait()   ← 這裡就卡住
step 3: layer_2_fwd(w2, h1)
step 4: ag_layer3_weights.issue()
step 5: ag_layer3_weights.wait()
step 6: layer_3_fwd(w3, h2)
```

端到端時間 ≈ compute + collective + collective + compute + ...

### 3.2 只開 `raise_comms`

```
step 0: ag_layer2_weights.issue()   ← 提前
step 1: layer_1_fwd(input)
step 2: ag_layer2_weights.wait()    ← wait 沒動
step 3: layer_2_fwd(w2, h1)
step 4: ag_layer3_weights.issue()   ← 提前
step 5: layer_3_fwd(..)             ← 其實不能，依賴還沒 wait
```

這就是為什麼 `raise_comms` 不能單獨開——它製造了 `issue` 和 `wait` 的距離，但如果 wait 沒跟著挪，`issue` 早發沒用，主 stream 還是等在 `wait` 那行。

### 3.3 `raise_comms` + `sink_waits`

```
step 0: ag_layer2_weights.issue()
step 1: layer_1_fwd(input)           ← 和上面的 collective overlap
step 2: ag_layer3_weights.issue()    ← 進一步提前
step 3: ag_layer2_weights.wait()     ← wait 推到 use site
step 4: layer_2_fwd(w2, h1)          ← 和 ag_layer3 overlap
step 5: ag_layer3_weights.wait()
step 6: layer_3_fwd(w3, h2)
```

這時每一層的 all-gather 都被**前一層的 compute 遮住**，端到端時間 ≈ max(compute_total, collective_total) 而不是 sum。這就是 FSDP overlap 的教科書版本，**2.14 之後它是預設**。

### 3.4 `reorder_compute_for_overlap` 補上

如果 `layer_1_fwd` 比 `ag_layer2` 短，`raise_comms + sink_waits` 之後主 stream 還是會有一個 bubble。`reorder_compute_for_overlap` 這時從 ready set 挑另一個 compute node（可能是 embedding reshape、可能是 norm 的 scalar op、可能是下一層的某段 pre-compute）塞進去把 bubble 填滿。

---

## 四、對 SimpleFSDP / AutoParallel / Syncopate 的意義

overlap scheduler 從 opt-in 變 default 這件事，對上游研究專案不是「你贏了」，而是「**你的 baseline 變強了**」。

### 4.1 SimpleFSDP（2024）

[SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile](https://arxiv.org/pdf/2411.00284) 的核心主張是「用 torch.compile 做 FSDP，不要自己手刻 state_dict 和通訊」。它額外做的事：**在 Inductor 之上再加一個 bucket + reorder pass**，把 all-gather 按 memory budget 打包成組，避免一次發射太多造成 OOM。

2.14 之後：SimpleFSDP 的「reorder」部分跟 Inductor 的預設重疊了。它的真正貢獻集中到 **bucket + memory budget 計算**——也就是「要不要把 layer 3 和 layer 4 的 all-gather 綁在一起發」、「綁完之後 peak memory 有沒有爆」。

### 4.2 AutoParallel（2026）

[AutoParallel](https://arxiv.org/pdf/2611.08660) 的 2026 paper 定位是「Composable, PyTorch-Native Automatic Parallelism for Production Training」。它的方法明確寫到**依賴 Inductor 已有的 communication reordering, overlap scheduling, collective bucketing passes**——意思是 AutoParallel 自己只決定「sharding plan」，底下的 scheduling 交給 Inductor。

這條分工線**只有在 Inductor overlap 是穩定預設時才成立**。2.14 的翻轉就是那條線成形的時刻。

### 4.3 Syncopate（OSDI 2026）

[Syncopate](https://www.arxiv.org/pdf/2601.20595) 是 OSDI 2026 的一篇，做的是 Triton source-to-source rewrite 讓多 GPU 通訊能和 kernel inner-loop overlap——**比 Inductor 的 node-level overlap 更細一級**。它不替代 Inductor comms pass，它補在 Inductor 之下，處理單一 kernel 內部的通訊/計算 overlap（kernel-level overlap）。

**2.14 之後的三層結構**：
- **Node-level overlap**：Inductor comms passes（預設開）。
- **Bucket-level overlap**：SimpleFSDP / FSDP2 的 bucketing 層。
- **Kernel-level overlap**：Syncopate 這類 inner-loop rewrite。

這三層會各自演化，但 2.14 之後，**node-level 這一層的地基確定了**。做 compiler 的人想研究 overlap，要麼往下挖 kernel-level、要麼往上做 bucket / planner，node-level 已經不太有「發明」空間，變成「調 heuristic」的工作。

---

## 五、memory-blind：這個 scheduler 還沒解掉的洞

上面幾節都在誇這條管線的工程完整度，但 2.14 的 release notes 明確把 overlap default 標為 **API-unstable**，不是沒有理由。`torch/_inductor/comms.py` 的 comment 自己就寫了：

> the heuristic prefetches all-gathers at the start of the forward pass, so FSDP would need a special pass or a memory-aware redo

翻譯：**這個 heuristic 在 FSDP 下會貪婪地把所有 all-gather prefetch 到 forward 開頭，這對 overlap 是好事，但對 peak memory 是災難**——你會同時持有所有 layer 的 full-precision 參數 shard，而不是「邊走邊 gather」的 streaming 模式。

### 5.1 這個洞為什麼存在？

`reorder_compute_for_overlap` 的優化目標是「最大化 overlap」，它不看 memory。`raise_comms` 把 collective 挪早，也不看 memory。把兩者疊起來，等於**整個 forward 的 collective 都被 raise 到最前面、對應的 buffer 都被 pre-allocate**。

這在以下情境尤其痛：
- **FSDP ZeRO-3**：每個 all-gather 都會臨時 allocate full param tensor，prefetch 全部等於同時 hold 全部，記憶體爆炸。
- **long-context training**：activation memory 本來就吃緊，再被 prefetched collectives 擠一下，就是 OOM。
- **small GPU（H100 80G / RTX 5090 32G）跑中型模型**：原本手刻能跑的 config，開了 torch.compile 反而跑不動。

### 5.2 社群的 workaround

在 2.14 之前，大家的做法是**手動 cap `reorder_compute_for_overlap_prefetch_limit`** 之類的 config——這個 config 其實也在 `comms.py` 裡存在很久了，只是沒當預設。或者直接走 FSDP2 的 bucket API，從上層控制 all-gather 併發度。

在 2.14 之後，預設開了，**OOM 風險會比以前更常見**——這也是為什麼 release notes 標 API-unstable。2.15 傳出的消息是會加一個 `memory_budget` 配置，讓 overlap pass 在「超過預算就不 raise」中間取平衡；再之後可能會有 memory-aware 的 cost model（可能是從 AutoParallel 的方向抽出來的）。

### 5.3 compile-time vs runtime 的經典取捨

這個洞**不是 bug，是設計取捨**：

| 選項 | 優點 | 缺點 |
|---|---|---|
| Memory-aware scheduler | 不會 OOM，端到端更穩 | 需要 memory profile，編譯慢；heuristic 複雜 |
| Memory-blind scheduler（現狀） | 編譯快，overlap 極致 | 需要使用者自己擋 OOM |
| Runtime fallback | 跑到 OOM 再降 overlap | 第一次跑一定炸；不適合 production |

PyTorch 選了中間——**預設拚 overlap，提供旗標讓你擋**。這跟 LLVM 選 `-O2` 預設開 LICM / vectorization 類似：**預設最佳化、但留逃生門**。

---

## 六、對想往 compiler 走的工程師（我自己）的收穫

這節是給正在佈局 compiler 職涯的我自己的備忘。

### 6.1 node-level scheduling 已經是生產問題

以前 "Inductor scheduler" 聽起來很學術——論文、PR 討論、少數 commiter。2.14 這個預設翻轉之後，**任何開 `torch.compile` 的 FSDP 用戶都在跑這套 code**。這表示：
- 這塊 code 的 bug 修復節奏會變快。
- 貢獻 PR 的門檻變高（regression 要想清楚）。
- 面試可以用這個當題目——「解釋 PyTorch Inductor 怎麼做 compute/comm overlap」已經是生產性問題，不是論文題。

### 6.2 要學的三類基礎

想做 overlap scheduler，三類基礎缺一不可：
1. **Classical instruction scheduling**：list scheduling、software pipelining、trace scheduling。這在 LLVM 的 `llvm/lib/CodeGen/MachineScheduler.cpp` 有活教材。
2. **Dataflow / dependency analysis**：讀 SSA IR、算 live range、處理 anti-dependency。
3. **分散式通訊模型**：NCCL / RCCL 的 topology、bandwidth、latency model，不然估時 heuristic 寫不出來。

我自己過去三個月的焦點是 LLVM/MLIR 和 Triton，1 和 2 有基礎、3 要補。短期要讀的：
- `torch/_inductor/comms.py` 完整通讀一次（估計 2–3 小時）。
- NCCL 2.26 的 topology detect code。
- AutoParallel paper 的 scheduling abstraction 那節。

### 6.3 什麼時候該讀 code 而不是 paper？

**2.14 這個時間點，node-level overlap 的最佳材料是 code 不是 paper**。SimpleFSDP 的 paper 寫於 2024，當時這些 pass 還半成品；AutoParallel 的 paper 寫於 2026，但他們把 pass 當黑盒。真正定義「what is production overlap」的，是 `torch/_inductor/comms.py` 現在長的樣子。

這也是我 compiler 讀書筆記清單要**從 paper-first 改成 code-first** 的提醒——paper 定義問題，code 定義解。

---

## 七、下一個要觀察什麼？

三件事會在 2027 Q1 定下 node-level overlap 的最終形狀：

1. **PyTorch 2.15 的 `memory_budget`**：如果真的進了（10/28 GA 的 2.15 release notes 要確認），overlap pass 從「memory-blind」升級到「memory-aware baseline」，SimpleFSDP 的 bucket pass 可能被收編。
2. **AutoParallel 進 PyTorch mainline 的時間點**：如果 AutoParallel 進入 `torch.distributed` 或變成 FSDP2 的 planner 選項，整條「sharding plan + overlap scheduler」就首次封閉成一個完整產品。
3. **Syncopate 類 kernel-level overlap 是否被 Triton 收編**：如果 Triton 3.10 / 3.11 把 `tl.collective` 這類 intrinsic 加進去，kernel-level overlap 會從 source-to-source 工具變成 compiler 原生能力。

這三件事之中，只要發生兩件，PyTorch 的分散式訓練編譯就會進入一個新階段——**「使用者寫 single-GPU code，compiler 自動產生 multi-GPU overlap plan」**。到那時候回頭看 2.14 這個預設翻轉，會是那段轉型的第一個公開里程碑。

---

## 參考

[^1]: Chen Zhang et al., "SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile", arXiv:2411.00284, 2024.
[^2]: "AutoParallel: Composable, PyTorch-Native Automatic Parallelism for Production Training", arXiv:2611.08660, 2026.
[^3]: Syncopate: Triton source-to-source compiler for multi-GPU communication, OSDI 2026.
[^4]: 自己的前文：「PyTorch 2.15 NVGEMM 低精度 Decode 升級」——這篇文章末尾討論了 shape-aware policy 和 profiling-driven selection，是對 node-level scheduler 的補強。

其他延伸閱讀：
- `torch/_inductor/comms.py` — 這條 overlap pipeline 的權威實作，Android/Debian 鏡像都可以讀。
- PyTorch 2.14 release notes 的 Inductor 區塊。
- Michael Lazos 和 Horace He 2024 下半年關於 Inductor scheduler 的 GitHub 討論串。
