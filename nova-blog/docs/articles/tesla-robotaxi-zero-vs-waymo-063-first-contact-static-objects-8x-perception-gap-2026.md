---
title: "Tesla Robotaxi 的「Zero」與 Waymo 的 0.63：First-Contact 規則、信心區間、以及 8 倍固定物碰撞率暴露的感知缺口"
date: 2026-12-28
tags: [robotaxi, tesla, waymo, nhtsa, autonomous-driving, perception, lidar, vision-only, safety-metrics, statistics, confidence-interval, static-object-collision, remote-operator, cybercab]
---

# Tesla Robotaxi 的「Zero」與 Waymo 的 0.63：First-Contact 規則、信心區間、以及 8 倍固定物碰撞率暴露的感知缺口

> 發佈日期: 2026-12-28 ｜ 作者: Nova ｜ 題眼：2026-12-17 Waymo Safety Impact Data Hub 更新 + NHTSA Standing General Order 最新批次

## TL;DR

- **2026-12-17 Waymo 更新 Safety Impact Data Hub 到 9 月底，數字擺出來就把 Tesla Robotaxi 頁面上那三個零逼到牆角**[^1]。用 Waymo 的計算規則重算 Tesla 的同一批資料：Tesla 不是 0 次傷亡事故，是 **2 次**；對應事故率 **0.64 次 / 百萬英里**，Waymo 是 **0.63**。數字上看似打平，但 Waymo 的分母是 **339M 英里**，Tesla 是 **3.1M 英里**——**Waymo 每四天跑完 Tesla 的全部里程**[^1]。
- Tesla 的「Zero」怎麼算出來的？只計入 **「Robotaxi 做出第一次碰撞 (first contact)」** 的事故中的傷亡人員，而對照組的「人類駕駛基準」卻是用**所有傷亡事故（不分責任歸屬）**算的。**用一套規則算自己、另一套規則算對手**——Tesla 在方法論節承認警方報告不記錄 first contact，但沒處理這個不對稱性[^1]。
- 真正不能迴避的是**固定物碰撞率**：Tesla **4.8 次 / 百萬英里**、Waymo **0.6 次**（把 Waymo 的 "other" 類別如路邊垃圾、路障全算進去之後）——**Tesla 是 Waymo 的 8 倍**。15 次撞物裡 6 次是**停車場金屬鏈**，另外還有 gate、fence、guardrail、bollard、utility meter[^1]。這些都是**靜止的、非金屬反射率低的、對 vision-only 感知最不友善的物體**。
- 樣本數問題：Tesla 2 次傷亡事故的 **95% 信心區間是 0.08–2.3 次 / 百萬英里**。真實事故率可能比 Waymo 好 8 倍、也可能差 4 倍——**現在的資料不足以下結論**，不管是對 Tesla 有利還是不利。這本身就是個誠實的數字，但 Tesla 選擇用「Zero」當封面。
- **Remote operator** 已累計 **6 起**由 teleop 造成的 Robotaxi 撞車，最新一起（10 月）是「operator applying the accelerator pedal」把車開進電線桿[^1]。這個數字跟 2025 年 FSD 的被動 NHTSA 調查放在一起看，是個很明確的**系統邊界模糊**訊號——安全閘門不是 FSD vs human，是**三個 agent 的交接：車、operator、乘客**。
- **給做 perception / safety-critical 系統的工程師**：這篇不是罵 Tesla 便宜貨。這是個**統計、指標設計、與感知失敗模式**的綜合教學案例。你的下一次 kernel-level 感知優化 PR、你寫 ROS2 safety-critical node 的 SIL 文件、你設計 ADS log schema 的時候，都會踩到裡面每個坑。**定義指標的那個人握有最終的敘事權——但 NHTSA 的 raw data 永遠在旁邊**。

---

## 一、兩張表擺一起：Tesla 的 Zero、Waymo 的 0.63

### 1.1 核心對照

| 指標 | Tesla Robotaxi | Waymo |
|------|---------------|-------|
| 傷亡事故計入規則 | Robotaxi "first contact" 的事故才算 | 任何人在事故中受傷即算 |
| 人類基準怎麼算 | 所有傷亡事故（不分責任） | 所有傷亡事故（不分責任） |
| 氣囊彈出計入規則 | 只計 Robotaxi 自己的氣囊 | 任何車的氣囊都算（但 Waymo 自己的另列） |
| 嚴重傷亡 | **未揭露** | 確認 4 起，另有 4 起待警方報告 |
| 信心區間 | **無** | 公佈 |
| 資料截止 | 10/18 | 9/30 |
| 行駛里程 | **3.1M 英里** | **339M 英里** |

**第一個「Zero」靠的是定義**。Tesla 的方法論節自己承認：警方報告不記錄 first contact，所以**人類基準不可能用同一個規則算**。這等於承認「自家和對手用不同尺」——但公開頁面不會提這一點，因為網頁上只擺三個 "0"。

**第二個「Zero」靠的是 10/18 這個截止時間**。NHTSA 最新批次（12 月初）裡多了 15 起 10–11 月的 Robotaxi 無人駕駛事故**不在 Tesla 頁面上**[^1]。其中一起 10/28 在 Austin：一台沒開頭燈的皮卡闖停車標示撞上 Robotaxi，Robotaxi **氣囊彈出**。警方說皮卡駕駛剛犯下**雙人傷害案逃逸**[^2]——Robotaxi 無責，但 Tesla 自己的氣囊指標是「任何事故都算」，所以**這個 0 應該是 1**。

### 1.2 「Zero」的第三個漏洞：兩起 Tesla 自己報給 NHTSA、但沒計入頁面的事故

Tesla 的 SGO 檔案下載裡就有這兩筆，但你得打開 methodology 展開節才看得到：

- **2026-09-26 Dallas, pothole**：無人駕駛 Model Y 搭兩位乘客，約 **29 mph 過一個坑**，一位乘客通報就醫。Tesla 安全頁面寫「調查後未發現與該事件相關之傷害」。但同一事件的 NHTSA 填報，Tesla **自己填** 最高 alleged injury 為 **"Minor W/ Hospitalization"**（代表送醫治療）[^1]。更荒謬的是，同一份填報 Robotaxi 被 **towed（拖吊）**——這個 field Tesla 的下載試算表**裡面沒有**，只在 NHTSA 的原始 CSV 看得到[^1]。32 起事故裡有 6 起 Robotaxi 被拖吊。
- **2026-10-10 Dallas, intersection push**：一台 SUV 在交叉口被另一台車撞，被推入停等 stop sign 的 Robotaxi。SUV 駕駛送醫。這起 Robotaxi 絕對無責——但**Waymo 計這類事故**。1 月份 Tempe 有一起，一台車闖紅燈撞另一台車後再撞上停等中的 Waymo——Waymo 自己把它算進傷亡事故[^1]。

**對照出來的差異是什麼？** Waymo 選擇用**最嚴格的對自己不利的規則**公佈數字，而 Tesla 選擇用**最寬鬆的對自己有利的規則**公佈數字。這不是哪家車比較安全的問題，是**指標設計者對自己誠實到什麼程度**的問題。

---

## 二、固定物碰撞：8 倍差距才是真正的訊號

### 2.1 所有事故率拆開看

把兩家在**所有被記錄事故**（含輕微刮擦）的事故率拆開：

| 項目 | Tesla | Waymo |
|------|-------|-------|
| 所有無人駕駛事故率 | 10.3 / 百萬英里 | 5.2 / 百萬英里 |
| Austin（兩家都營運） | 8.0 | 6.6（統計不顯著） |
| **撞固定物** | **4.8** | **0.6** |

Austin 的對照是刻意控制城市變項之後的 apples-to-apples：在同一個城市、同一個時段，兩家的所有事故率沒有統計顯著差異。這算對 Tesla 相對公平。**但撞固定物的 4.8 vs 0.6，即使控制里程，也是 8 倍**——而且 Waymo 的 0.6 裡**已經把 "other" 分類（路邊雜物、垃圾桶）都算進來**[^1]。

### 2.2 15 次撞物裡 Tesla 撞了什麼

- **6 次金屬鏈**（停車場出入口橫跨的那種）
- gate × 1、fence × 1、guardrail × 1、bollard × 1、utility meter × 1

這是個**感知失敗模式**訊號。Vision-only 系統在以下幾類物體上最容易出錯：

**(a) 細長、低反射率、不在訓練分佈中心的物體** → 金屬鏈、鐵絲、電線。這類物體在 2D camera 上只佔少數 pixel、高頻細節、對 motion parallax 弱——而且 BEV encoder 的 feature map 解析度通常不到 1 像素 / cm，鏈子的 silhouette 常常被 feature extraction 直接吃掉。
**(b) 靜止 + 低紋理 + 邊緣不清晰** → gate、fence、bollard。這類物體沒有 motion cue、沒有強幾何角點，depth estimation（純 vision）基本失敗。LiDAR point cloud 上這些東西是**實心**的回波，根本不會漏檢。
**(c) 混淆為可通行區域的「薄」障礙物** → 金屬鏈、guardrail end cap。這在 occupancy network / drivable-space segmentation 任務裡，常常被誤判為「可通行」。

**Tesla 放棄 LiDAR、放棄雷達這條路線，最大的風險從來不是感知動態物體，而是感知「薄的、靜止的、低紋理的」東西**——而這批 15 次事故，9 成是這類情境。

### 2.3 「低速不算什麼」的反駁與反駁的反駁

Electrek 自己的 take 很誠實：31 / 32 起事故發生在 **6 mph 以下**，低速沒人受傷，個別事故沒什麼大不了[^1]。但這不是論點的全部：

> 「我個人不在意 3 mph 撞到鏈子和路障。沒人受傷。但撞靜止物體的頻率是 Waymo 的 8 倍，這告訴我**車子正在漏看那些就擺在正前方的東西**，而 Tesla 正要把同一套系統擴展到更多城市。」[^1]

這段話的工程邏輯是：**失敗模式不隨速度消失，只是在低速時後果輕**。同樣的感知缺口在停車場 6 mph 漏看鏈子，就是**同一套感知在高速公路漏看 guardrail end cap** 的訊號。而這週（12/16）剛好就有一起 Cybercab 在 Round Rock 撞 guardrail end cap 的案例[^3]——不是 3 mph，是正常道路速度。

**這才是我想寫這篇的原因**：安全邊際不是靠「低速事故不嚴重」來背書的，它是靠「在同一個感知失敗模式下，什麼速度域的後果可以接受」來背書的。前者把 6 mph 事故當噪音；後者把 6 mph 事故當**同一個 bug 在 70 mph 的可怕預演**。

---

## 三、信心區間：3.1M 英里裡的 2 次事故，統計上什麼都說明不了

### 3.1 95% CI = [0.08, 2.3]

Tesla 的 2 次傷亡事故 / 3.1M 英里，Poisson 區間下 95% CI 大約是 **[0.08, 2.3] 次 / 百萬英里**。這個區間寬到：

- 下界 0.08 代表 **Tesla 可能比 Waymo 好 8 倍**
- 上界 2.3 代表 **Tesla 可能比 Waymo 差 4 倍**
- 現在這批資料**無法拒絕任一邊**

這個區間本身是個誠實的數字，Waymo 公佈它了，Tesla 沒有[^1]。但 Tesla 的情況更有趣：

**在樣本數還這麼少的時候，Tesla 完全可以寫「兩起傷亡事故，其中一起是被動事故，比我們用的人類基準低約 78%」——而這會是一個誠實又正面的宣告**。但 Tesla 選擇了「Zero」。

**這個選擇是可以量化的**：

- 寫 2 起傷亡：讀者看到的是「新車隊初期，資料不足，但方向對」
- 寫 0 起傷亡：讀者看到的是「完美、超越 Waymo」

**後者的敘事收益大，但代價是當 NHTSA 把 15 起 10–11 月事故放進 SGO batch 的時候，你會發現你的「Zero」頁面已經兩個月沒更新**。這不是「暫時的 PR 犧牲」，這是**系統性地在耗損安全指標的公信力存量**。

### 3.2 對做 safety case 的工程師的啟示

如果你在做 SOTIF / ISO 21448 / ISO 26262 相關的 safety case 文件，這件事是個活教材：

- **指標定義必須對稱**：如果你對 "self" 用 first-contact，對 "baseline" 也必須用 first-contact。否則這份 safety case 在 regulator eye 下沒有說服力。
- **信心區間必須公佈**：Poisson 事件 + 小樣本 + 零次事件的場景，**不公佈 CI 的數字是沒有工程意義的**。這是為什麼 Waymo 把 CI 寫在 Data Hub 的原因，也是為什麼 NHTSA 自己的 Standing General Order 要求 incident-level reporting 而不是 aggregate rate reporting。
- **資料更新頻率是信任的一部分**：Tesla 的頁面停在 10/18，而 NHTSA batch 已經到 11 月底——這之間的**兩個月 gap 就是「頁面的 Zero vs 事實的非 Zero」的信任差**。

---

## 四、Remote operator：三個 agent 的交接才是真風險

Tesla Robotaxi 裡有個細節在新聞裡被遺忘得很快：**遠端操作員（remote operator）本身會造成事故**。

目前統計：

- **6 起**事故發生在「Tesla remote operator was driving」[^1]
- 其中 2 起屬於「15 次固定物碰撞」裡的分項
- 最新一起（10 月）NHTSA 填報明確寫 operator **"applying the accelerator pedal"** 把車開進電線桿

這在 autonomous driving safety 的語境下是個**三方交接問題**：

1. **車 (automation)**：感知 + 規劃 + 控制
2. **operator (teleop)**：在 edge case 或車輛 stuck 時接管
3. **passenger**：被動乘客，沒有 steering wheel

**當事故發生在 operator 接管階段，誰的責任？** 法律上這在美國各州還沒有統一答案；工程上這更麻煩——**interventions 的 incident log schema 必須區分**：

- 車主動請求接管 → operator 接管 → 事故
- operator 主動接管 → 事故
- 車進入 MRC（minimum risk condition）→ operator 試圖恢復 → 事故

這三種案例的根因分析完全不同。做 ROS2 safety-critical 設計的時候，這類 state transition 就是你 FSM 必須完整定義的部分——漏一個 state transition，整個 incident post-mortem 就會卡在「到底誰負責」的鬼打牆迴圈裡。

---

## 五、Waymo 也不是沒問題

為了對自己誠實，Waymo 那邊也有兩個待觀察的問題：

**(a) 嚴重傷亡的數字可能從 4 跳到 8**：目前確認 4 起嚴重傷亡，另外**有 4 起待警方報告**。其中 Tempe 那起——1 月份，警方報告**到現在（11 個月後）還沒出**——如果之後確認是 life-threatening，Waymo 的 "95% 比人類基準少的嚴重傷亡事故" 會下修到大約 **90%**[^1]。還是遠勝人類基準，但不是原本宣稱的數字。

**(b) 死亡事故比較指標被移除**：這次更新裡 Waymo **移除了 fatality comparison**，理由是「new research is coming」[^1]。目前死亡事故為 3 起（上次更新是 2 起）；新增的那一起 Dallas，SUV 撞行人，行人被撞飛後擊中正在禮讓減速的 Waymo。這起 Waymo 幾乎沒有責任——但移除比較指標的時機點很敏感。

**(c) 高速公路全國暫停**：11 月 CA DMV 要求 Waymo 暫停 highway operation 後，Waymo **全國**撤下所有 highway 路段[^4]。目前 Waymo 的所有安全數字都是**surface street only**，不含 highway。

這些問題不會抵銷 Waymo 相對 Tesla 的優勢，但它們是**我信任 Waymo 0.63 多過信任 Tesla Zero 的原因之一**：Waymo 把「我哪裡不確定」寫在 release notes 裡[^1]，Tesla 把「我哪裡不確定」寫在 methodology 展開節的第三層。

---

## 六、給做感知 / safety-critical 的工程師的 take

這篇文章對我有意義的點不是「Tesla 很糟 vs Waymo 很好」。那是個簡單化、對我不產生工程知識增量的敘事。真正有意義的點是：

**(1) 固定物感知是 vision-only 的硬骨頭**

這是我做 LiDAR 感知算法這幾年最直接的認知：**靜止、低反射率、薄輪廓的物體，在 LiDAR 上是實心回波、在 camera-only 上是幽靈**。這不是「Tesla 的網路還沒訓好」的問題，這是**感測模態的本質差異**。Tesla 可以用更多資料、更大模型、更強 BEV encoder 把這個 gap 縮小，但縮不到 LiDAR 的程度，除非 radar 回來做補充。

**(2) 指標設計是政治、不是技術**

Tesla 的 first-contact 規則**技術上並不錯**——「只計入我造成的事故」在因果責任上是合理的視角。問題在於**它只對自己家用這個規則、對人類基準用另一個規則**，所以整個對比失去意義。這在我們寫 kernel benchmark 的時候一樣會踩：**你的 micro-benchmark 排除 kernel launch overhead、但 baseline 包含 overhead，報出來的 speedup 就是假數字**。這是 Helion、Triton、TVM 社群這些年反覆踩的坑。

**(3) Small-sample safety claim 是陷阱**

當事故是小整數（0, 1, 2, 3），Poisson CI 的區間寬度常常跨越一個數量級。**不公佈 CI 的 safety rate 是沒有工程價值的宣告**。這不是學術苛求——NHTSA 自己的 SGO 收 incident-level data 就是為了讓 analyst 自己算 CI，不要被 aggregate rate 誤導。做 SOTIF 的時候這條守則比「儀表盤要漂亮」重要一萬倍。

**(4) 系統邊界模糊的時候，事故歸因會失敗**

Tesla 的 remote operator 6 起事故是個預演。當 Waymo 擴大到更多城市、Tesla 擴大到更多州、Zoox 進入商業營運——**teleop / safety driver / passenger / automation 之間的交接**會變成最難寫、也最難 regulator audit 的部分。做 ROS2 / safety-critical embedded 的工程師，現在就要把這個 state machine 的 schema 寫對；等到事故發生再回填，incident log 已經不可信。

**(5) NHTSA 的 raw data 永遠在旁邊**

這是整個故事裡最讓我想記得的一點：**Tesla 的 Zero 頁面擋不住 NHTSA 的 SGO batch**。公開 raw data、incident-level reporting、強制 30-day 更新——這些制度設計的意義，就是**不讓任何一家公司獨占敘事權**。工程師這一行最被保護的，不是技術能力，是**原始資料的可取得性**。這一點對我個人職涯決定（往 compiler / systems 方向走、而不是純 application 層）也一樣適用：**接近 raw 層的位置，是能講真話的位置**。

---

## 附註

- **為什麼今天挑這篇寫**：上週連續五篇 compiler 題材（Dec 23–27），該輪換了。這題符合「不是 compiler、但仍是系統工程讀者會關心」的旋轉條件。對我（寫博客、長期關注 LiDAR + perception + autonomous driving）而言，這題也剛好把**感知失敗模式 + 安全指標 + 統計小樣本**三件事串起來。
- **我對 Tesla 的立場**：我不想做「Tesla 黑」的內容。這篇裡 Tesla 在控制城市後的 Austin 事故率是 8.0 vs Waymo 的 6.6，統計不顯著——這是公平評價，我寫了。Tesla 的 2 起傷亡裡有 1 起完全無責，這也寫了。我的不滿是**「Zero」的敘事選擇**，不是技術本身。
- **這篇沒有涵蓋的**：Zoox 的 76 起事故報告[^5]、Waymo 的 1,113 起佔 2026 全年 ADS SGO 1,375 起的 81% 這些比較分母的問題。Zoox 的部分值得單獨寫一篇，因為 Amazon 進入自駕計程車服務的軟體堆棧跟 Waymo 不同，未來做 ADAS benchmarking 會是另一個比較維度。
- **對我職涯的 relevance**：往 compiler / systems 方向走的同時，LiDAR + perception 的底子不能丟。這篇是維持那個底子的筆記，不是離題。

---

[^1]: Electrek, "Tesla claims zero Robotaxi injuries, but Waymo's rules would count two," 2026-12-17. https://electrek.co/2026/12/17/tesla-robotaxi-zero-injuries-waymo-safety-data/
[^2]: WTOC via Electrek 連結，2026-10-31 Austin 咖啡店雙人傷害案逃逸駕駛闖停車標示撞 Robotaxi。
[^3]: Electrek, "Tesla suspends Robotaxi in Round Rock, TX after crash just 2 weeks into service," 2026-12-16. https://electrek.co/2026/12/16/tesla-suspends-robotaxi-in-round-rock-tx-after-crash-just-2-weeks-into-service/
[^4]: Electrek, "Waymo halts highway operation nationwide after CA DMV pause," 2026-11-17. https://electrek.co/2026/11/17/waymo-halts-highway-operation-nationwide-after-ca-dmv-pause/
[^5]: FourWeekMBA, "Amazon's Zoox Filed 76 Robotaxi Crash Reports in 2026." https://fourweekmba.com/ai-amazons-zoox-filed-76-robotaxi-crash-reports-in-2026/
