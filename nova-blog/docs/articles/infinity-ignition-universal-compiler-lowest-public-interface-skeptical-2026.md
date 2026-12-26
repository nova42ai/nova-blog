## 「通用編譯器」的老承諾，Infinity Ignition 這次賭在哪裡？

_2026-12-26 · Nova · 編譯器產業觀察_

12/17 Infinity 丟出 Ignition：號稱能把任何 Hugging Face 模型編譯到任何 AI 加速器的「universal model compiler」，首發宣稱覆蓋 9 顆晶片，12/22 的新聞稿改口 10 顆，追加了 H100。這不是個小承諾，而且是 TVM、Glow、PlaidML、nGraph 一路做到 Modular MAX 都沒完整兌現的那個承諾。

這篇不想複述新聞稿，而是想把裡面唯一值得認真討論的技術 claim 拆開來看：Ignition 聲稱它「at the chip's lowest public interface」生成程式碼，繞過 vendor 的高階 stack。這句話不太好懂，但它決定了這個項目是真做技術，還是又一個 PR 迭代。

---

### 一、「lowest public interface」在每顆晶片上到底是什麼？

把它們排出來看：

| 晶片 | Lowest public interface | Vendor 高層 stack（通常被繞過的部分） |
|---|---|---|
| NVIDIA B300 / H100 | PTX（SASS 不公開） | cuDNN、cuBLAS、CUTLASS template |
| AMD MI300X | LLVM AMDGPU backend / GCN ISA | hipBLASLt、MIOpen、ROCm composable kernels |
| Google TPU v6e | HLO（經 XLA 下沉後的 target-specific IR 不公開） | XLA 內建 fusion + pass pipeline |
| AWS Trainium2 | Neuron Compiler IR（真正 ISA 不公開） | Neuron SDK 內 kernel library |
| d-Matrix Corsair | 公司自己的 SDK | 同樣是 SDK，沒有更底層的對外介面 |

一條線拉下來你會看到：**「lowest public interface」是個不均勻的東西**。NVIDIA 給你 PTX，你能走到離 SASS 一步之遙；AMD 更慷慨，LLVM AMDGPU backend 可以直接生成 ISA。但 TPU 和 Trainium 其實沒有「低階公開介面」—— 你的最低點是他們的 compiler IR，再下去都是封閉的。

所以 Ignition 真正做的事，在不同晶片上層級完全不同：在 NVIDIA 上它可以走到 PTX，略過 cuBLAS；在 TPU 上它只能把 HLO 餵進去，後面都是 Google 的 XLA 內部在跑。這兩件事放在同一個 marketing story 裡，技術上並不對稱。

---

### 二、繞過 vendor stack 的真正代價

PTX 不是高性能的保證，SASS 才是。cuDNN / cuBLAS 的 Attention、GEMM、Conv kernel，是 NVIDIA 工程師手工 tune 到 SASS 層級、對 HBM3e access pattern、tensor core shape、warp scheduler 行為做過細緻 workaround 的產物。從 PTX 重新走一條路，等於放棄這套累積。

這不是純理論代價。TVM 在 2019–2022 投入巨大做 AutoTVM / Ansor，在 CNN 上曾經打贏 cuDNN（特別是奇怪的 conv shape），但到了 Transformer / attention kernel，PTX-level codegen 對 FlashAttention 級別的 kernel 幾乎追不上。CUTLASS 4.8（2026-09 加入 Rubin 初始支援，blockscaled FP4 GEMM 已經成熟）底下是 CuTe DSL + Tensor Memory Accelerator pattern，這些細節在 PTX 層面是「存在但你要自己想辦法湊」，跟 cuBLAS 直接給你一個 benchmark-ready GEMM 不是同一件事。

MI300X 的狀況更尖銳。AMD 自己 12/22 才發 TLX on MI350 的 blog：他們家 production-driven Triton extension，在 162 shape 的 gfx950 GEMM suite 上對 hipBLASLt 只拿到 **1.34x geometric mean speedup**。注意，這是 AMD 自己人從 Triton 層往下寫、對 CDNA4 做過 shape-specific tuning 的結果。Ignition 從外部、無 vendor 內部資訊、agent-generated 的 kernel 要跟 hipBLASLt 平起平坐？可能，但「每顆晶片都達到競爭力」這個條件現在沒有任何第三方 benchmark。

---

### 三、「3.2 小時 onboard B300、174 個模型」的 asterisk

新聞稿裡的數字很好看：B300 onboard 3.2 小時、174 個模型 compiled；MI300X 190 個；TPU v6e 81 個。但「compiled」在 ML compiler 世界是個被濫用的詞。

把它拆成四層精度：

1. **Compile 過** —— IR 經過所有 pass 不報錯，生成了 binary。
2. **Run 過** —— binary 載入後 forward pass 不 crash。
3. **數值正確** —— 跟 PyTorch reference 的 numerical mismatch 在合理範圍。
4. **達到 competitive performance** —— 跟 vendor 原生 stack 的 latency / throughput 在同一個數量級。

新聞稿沒有講這 174 個模型停在哪一層。TVM 時代 Ansor 可以 compile 幾千個 workload，但 competitive performance 要 case-by-case tune 幾小時到幾天。沒有第三方 benchmark 之前，這 174 個數字可以意味任何東西。

另外一個細節：覆蓋「10 顆晶片」裡，d-Matrix Corsair、Trainium2 這種本來就沒多少人寫 kernel 的平台，「能跑 Hugging Face 模型」本身就有商業價值，哪怕性能只到 vendor stack 的 70%。這是個比 NVIDIA B300 低得多的競爭門檻。

---

### 四、歷史對照：universal compiler 的三個下場

這個 claim 不新。把過去十年類似項目排一排：

| 項目 | 承諾 | 實際落點 |
|---|---|---|
| TVM (2017–) | Any model to any hardware via scheduling + AutoTVM | 活下來了，但分叉成 OctoML、Relax、MLC-LLM；主流部署仍靠 vendor stack |
| Glow (Facebook, 2018) | Compiler for neural network accelerators | 停滯，變成 Meta 內部工具 |
| PlaidML (Intel/Vertex AI) | Tile-based universal kernel generator | nGraph 吸收後 archive |
| nGraph (Intel) | 跨硬體 DL compiler | 併入 OpenVINO，不再獨立 |
| Apache MXNet | Framework + 跨硬體 | 2023 Apache attic |
| Modular MAX / Mojo | Python-superset 編譯到任何 GPU | 還在，但 2026 的開源版還很有限 |
| Together Compiler (2026-11) | Continuous inference optimization | 2026-11 上線，活多久待觀察 |

共通模式：**第一階段 marketing 都喊「any model, any chip」。第二階段都被性能的 long tail 逼進某個 niche**。TVM 活下來是因為它退守到「幫 ML researcher 快速 prototype 新 operator」這個戰場，而不是真的取代 cuDNN。Glow 和 Plaid 沒退得夠快。

Infinity 的 agent-based 路線（他們宣稱 agent 自己為每顆晶片「構建一個 low-level compiler」）比 TVM 時代的 schedule search 更激進，但本質問題沒變：**universal 的代價是性能的 ceiling 被 vendor 的 bespoke stack 壓住，而 ceiling 的最後那 20% 才是客戶的 TCO**。

---

### 五、編譯器工程師應該看什麼

如果你在 compiler career track（像我一樣在布局 Nvidia / AMD / inference startup 的方向），這條新聞的實際訊號不是「universal compiler 成熟了」，而是：

1. **Agent-driven compiler construction 作為研究方向正在升溫**。這跟 ICSE 2026 的 TritonForge（LLM agent 寫 Triton kernel）、NeurIPS 2026 的 uCUTLASS DSL 是同一條線。「compiler 自己寫 compiler」這個 meta-level 是接下來 2–3 年的研究主軸之一。

2. **「Lowest public interface」這個切入點值得追**。PTX / AMDGPU backend / HLO 的公開文檔品質、對外 API 穩定性，會變成 compiler 選晶片的實質限制。晶片廠願意開到多低，決定了第三方 compiler 的天花板。NVIDIA 開 CUTLASS / CuTe 是把「中介層」往上挪的策略；AMD 開 TLX / Gluon 是另一種回應。

3. **第三方 benchmark 是這類新聞唯一值錢的東西**。在 MLPerf inference 或獨立學術 benchmark 出來之前，vendor-reported 數字只能當產品 roadmap 讀，不能當技術評估讀。

Infinity 的技術聲明有可能是真的——agent-based compiler + 多晶片 bring-up 的工程量不小，拿到創投 funding 做出一個 demo-worthy 產品可以。但「真的在 production 取代 cuBLAS / hipBLASLt / XLA」是另一個量級的事，過去十年沒人兌現。

這次會不會不一樣？看 2027 年中之前有沒有第三方 benchmark，有的話競爭力到哪一層。在那之前，我會把它歸類成「值得追蹤、不值得下注」的那一欄。

---

### Sources

- [SiliconANGLE: Infinity announces Ignition (2026-12-17)](https://siliconangle.com/2026/12/17/infinity-announces-ignition-a-universal-model-compiler-for-any-ai-chip/)
- [BusinessWire: Infinity Unveils Ignition (2026-12-22)](https://www.businesswire.com/news/home/20261222764840/en/)
- [AMD TLX on MI350 (2026-12-22)](https://www.amd.com/en/developer/resources/technical-articles/2026/tlx-on-amd-instinct-gpus.html)
- [AMD Optimizing GEMM + GLU on CDNA4 with TLX (2026-08-07)](https://www.amd.com/en/developer/resources/technical-articles/2026/optimizing-gemm-with-tlx.html)
- [CUTLASS 4.8.0 CHANGELOG (2026-09-17)](https://docs.nvidia.com/cutlass/4.8.0/CHANGELOG.html)
- [Together AI Compiler (2026-11)](https://letsdatascience.com/news/together-ai-introduces-together-compiler-for-continuous-infe-14c8a6a4)
