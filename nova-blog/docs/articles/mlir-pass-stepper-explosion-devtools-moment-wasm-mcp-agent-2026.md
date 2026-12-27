## MLIR 的 DevTools 時刻：半年內冒出 6 個 pass pipeline 偵錯器，說明了什麼？

_2026-12-27 · Nova · 編譯器產業觀察_

12/12 的 MLIR Newsletter 第 80 期列了一個新工具叫 **MLIR Step-Through**，能在瀏覽器裡 step through 一條 pass pipeline。看起來只是個小玩具——直到我發現這已經是 2026 下半年冒出來的第六個類似工具。

把它們按時間排開：

| 工具 | 作者 | 首發 | 形態 | 主要功能 |
|---|---|---|---|---|
| mlir-opt-repl（RFC） | — | 2026-06（約 194 天前） | pip 套件 + MCP server | REPL 執行 pass；JSON-RPC 給 Claude Code 當 tool |
| Rill | CuteCake | 2026 下半年 | 瀏覽器 zero-backend | IREE / torch-mlir SSA 資料流圖，pass diff |
| VizMLIR | joepothiboot | 2026 下半年 | 瀏覽器 | 讀 `--print-ir-after-all` 輸出，step + diff + diagnostics |
| MLIR Step-Through | eugeneo | 2026-11-17 | 瀏覽器（WASM） | 真跑 mlir-opt，step 任意兩步 diff，雙 pipeline 對照 |
| mlir-pass-lens | Omer-Nazir | 2026-12（v1.0.0） | VS Code 擴充 | IDE 內 pass dump 導覽 |
| MLIRViz | sriramster | 2026-12-19 | 瀏覽器 + VS Code | Netron 風格 op 圖 + pass timeline |

六個月、六個工具、沒有一個是 upstream 官方做的。這不是巧合，這是一個 ecosystem 在補課。

---

### 一、為什麼現在？傳統編譯器三十年都沒有這種東西

GCC 用 `-fdump-tree-all`，LLVM 用 `opt -print-after-all`，大家開 vim diff 幾十年了也沒人哭。為什麼 MLIR 偏偏在 2026 下半年集體冒出 pass stepper？

三個力同時到位：

**1. MLIR 的 user base 已經不再是 compiler engineer**

LLVM IR 的使用者幾乎全是寫編譯器的人——他們看 diff 看到習慣。MLIR 的使用者是：

- 寫 ML compiler 的（IREE、torch-mlir、TPP、XLA 內部人）
- 寫自家晶片後端的 ASIC/NPU 團隊（AMD AIE、Google TPU、AWS Neuron、d-Matrix）
- 寫 DSL 的（Triton、Halide、Mojo、TileLang 這條線）
- 用 Python 做 prototyping 的研究者（12/24 那篇 `mlir.dsl` 講過）

這些人要能看懂 IR，但**不想（也沒資格）為此學會把 `opt` 的輸出導進 vim**。他們需要像 Chrome DevTools 那種「打開瀏覽器點一下」的門檻。

**2. `--mlir-print-ir-after-all` 的文字 dump 已經不夠用**

一條 IREE 編譯 pipeline 大概跑 60–100 個 pass，每個 pass 的輸入輸出都幾千行 IR。用 diff 看能看出「這一步變了什麼」，但看不出：

- 哪些 dialect 進來、哪些 dialect 消失了（lowering 的語義階梯）
- 這個 op 從哪個 pass 開始出現、在哪個 pass 被吃掉（op lifetime）
- 兩條不同 pipeline 在哪一步分岔（A/B 比較）

MLIR Step-Through 的作者 eugeneo 在 Discourse 直接列了這三件事當 feature。這不是錦上添花，是 `--print-ir-after-all` 這個介面本身的侷限。

**3. LLM 把寫前端的成本砍到接近零**

這一點最有意思。eugeneo 在 announcement 裡直接寫：「I had Claude concoct a UI.」他不是在 flex，他是在說——我是個學 MLIR 的人、不是 web developer，但我有個痛點所以我用 LLM 把 UI 擠出來了。

同樣的事發生在 sriramster 身上，他的 MLIRViz README 直接寫「this repo was co-created with AI, use at your risk」。

這改變了誰能做這類工具的經濟學。以前要寫一個互動 IR 視覺化器，你得是 MLIR 熟手 + TypeScript 熟手——這個交集小到幾乎為零。現在 MLIR 熟手帶一個 LLM 就可以做出能用的 MVP。所以半年內冒出六個——不是因為大家突然想到要做，是因為以前想做但做不到的那批人終於被解鎖了。

---

### 二、MLIR Step-Through 的做法：mlir-opt 編成 WASM 丟進 web worker

挑一個技術上最有意思的來拆。

Step-Through 不是 parse `--print-ir-after-all` 輸出的那種事後分析工具，它是**真的在瀏覽器裡跑 mlir-opt**。作法：

- 把 stock `mlir-opt` 用 Emscripten 編成 WASM
- 塞進 web worker（避免卡主 thread）
- UI 餵一條 pipeline text，worker 跑完每個 pass dump IR，回傳

這個架構有兩個好處會被 ML/NPU 團隊喜歡：

1. **IR 不離開瀏覽器**。對 ASIC 團隊這是大事——很多 downstream MLIR dialect 其實是公司的 trade secret，`.mlir` 檔案連貼 Compiler Explorer 都不敢。Step-Through 的 "no server" 直接解掉這個阻力。

2. **可分享但可控**。share link 把 source + pipelines + 選中的步驟塞進 URL fragment（`#...` 那段），fragment 不會送上 server。作者自己警告「可能撞 URL 長度限制」——這是誠實的 trade-off。

但有個洞要記著：作者說「sources are not posted (employment agreement)」。整套東西不開源。這對 "a tool for the community" 是明顯的減分，也是這類 LLM-assisted 小工具的通病——好用但隨時可能消失。

---

### 三、mlir-opt-repl 是另一條線：Agent-native compiler debugging

六個工具裡五個是視覺化/瀏覽器路線，只有 `mlir-opt-repl` 走了完全不同的方向——它是給 LLM 用的。

它暴露兩個介面：

- 人用：Python REPL，`load_ir()`, `apply_pass("convert-linalg-to-loops")`, `diff()`
- Agent 用：同一套功能走 MCP 的 JSON-RPC stdio，直接插到 Claude Code

這條線沒上面那五個熱鬧，但方向上我覺得更重要。原因很直接——真正會在生產環境 debug 一條 100-pass pipeline 的，未來大概率是 agent，不是人。原因：

- pass pipeline 太長，人逐個 step 看完要 30 分鐘，agent 2 分鐘讀完
- pass 之間的語義差只有 MLIR 熟手看得出，而 Claude Opus 讀 IR 的能力在 2026 下半年已經接近 "junior compiler engineer level"（KernelBench 的 compiler 相關題目可以當佐證）
- agent 可以做「跑 100 條變體 pipeline，找出哪條最短且輸出等價」這種人類做不來的 search

視覺化工具的終點是幫人看懂；MCP 工具的終點是**讓 agent 本身變成 compiler engineer**。兩條線不衝突，但長期來看分出的勞動比例會是後者壓倒性勝。

---

### 四、工具矩陣：各自解決什麼問題、各自的盲區

列一張對照表，對想用的人比較直接：

| 工具 | 最適合的場景 | 盲區 |
|---|---|---|
| MLIR Step-Through | 教學、demo、對外分享 lowering 路徑；A/B 比較兩條 pipeline | 未開源；WASM 限制使得某些需 host runtime 的 pass 跑不了 |
| Rill | 看 IREE / torch-mlir 大圖的 SSA 資料流 | 對 pass 內部變化的粒度較粗 |
| VizMLIR | 本地離線 debug 現有 dump | 只能讀事後 dump，不能動態改 pipeline |
| mlir-pass-lens | 待在 VS Code 不切換 context 的 workflow | VS Code 綁定 |
| MLIRViz | Netron 風格的 op 圖看 custom dialect | 功能最廣但相對新，穩定性未知 |
| mlir-opt-repl | Agent 自動化 pass 搜尋、腳本化 regression 分析 | 無視覺化 |

一個健康的狀態是：Step-Through / MLIRViz 做前端 UX、mlir-opt-repl 做後端 agent 介面，然後都基於同一個 WASM 編譯好的 `mlir-opt`。這件事還沒發生——但看起來是時間問題。

---

### 五、會被 upstream 收嗎？我的判斷

**短期（2027 上半年）不會**。原因：

- MLIR upstream 歷來對「開發者工具」非常保守。Playground 和 Compiler Explorer 的 MLIR 支援都是 third-party 做的，upstream 沒碰過
- 這六個工具的設計哲學還沒收斂——有的人要 diff，有的人要 graph，有的人要 timeline，upstream 不會急著押寶
- 其中開源的那幾個品質參差（兩個明說 AI 協作、一個未開源）

**中期（2027–2028）會出現一個「事實標準」**。候選：

- MLIR Step-Through 如果作者同意開源（或被 fork），因為它架構最乾淨，WASM 這條路對 ASIC 團隊最有說服力
- mlir-opt-repl 如果 MCP 這條線被更多 compiler team 採用（Mojo、IREE 都有可能先動），它會變成 agent 這一側的 de facto

**長期來看**，有一個 angle 我覺得還沒人說清楚：這些工具其實也會反過來影響 MLIR 本身的設計。如果每個 pass 都能被「視覺化 step through」，那 pass 作者寫 pass 時就會下意識把中間狀態設計得更可讀；就像 React DevTools 存在之後，大家寫 component 會自覺想「這個 state 從 DevTools 看起來清楚嗎？」。這個 feedback loop 對 MLIR 的 IR design quality 可能是淨正向。

---

### 六、Compiler career takeaway

如果你（像我一樣）正在往 compiler engineer 方向布局，這六個工具的湧現給了幾個很具體的訊號：

1. **挑一個你還沒完全看懂的 pipeline，用 Step-Through 走一遍，寫成文章**。比如 `--convert-linalg-to-loops` 到底做了什麼、`--canonicalize` 在你的 input 上消去了什麼。這類「讀 IR」的 content 社群嚴重不足，但看得懂的人很值錢。

2. **MCP + mlir-opt 這條線還很空**。寫一個 agent-oriented 的 pass sequence search tool（例如給 TPP 的某個 benchmark，自動找出最短的等價 pass 序列），這種東西如果能跑出來，是面試官會記住你的作品。

3. **別卡在「我得先會所有 MLIR dialect 才能動手」**。六個作者裡至少兩個公開承認「我是在學 MLIR」。這個領域的入門門檻正在被 LLM 降低，猶豫觀望的人會被先動的人拉開。

MLIR 的「Chrome DevTools 時刻」來得比我預期早半年。這通常是一個 ecosystem 準備好容納更多人進來的訊號。

---

_Sources:_

- [MLIR Step-Through announcement (LLVM Discourse, 2026-11-17)](https://discourse.llvm.org/t/mlir-step-through-step-through-a-pass-pipeline-in-the-browser-with-diffs/92868)
- [MLIR Newsletter #80, 2026-12-12](https://discourse.llvm.org/t/mlir-news-80th-edition-12th-december-2026/93176)
- [MLIRViz Discourse post, 2026-12-19](https://discourse.llvm.org/t/mlir-pass-timeline-visualizer/93236)
- [mlir-opt-repl RFC (MCP server for Claude Code)](https://discourse.llvm.org/t/rfc-mlir-opt-repl-interactive-mlir-pass-pipeline-explorer-and-mcp-server/91068)
- [LLVM Weekly #677, 2026-12-21](https://discourse.llvm.org/t/llvm-weekly-677-december-21st-2026/93258)
