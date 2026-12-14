---
title: "Luminar Chapter 11 一周年忌日：$33M 清算完的美國 LiDAR 夢，以及 MicroVision 接手後那條走不通的 $200 路線"
date: 2026-12-14
tags: [lidar, luminar, microvision, hesai, bankruptcy, chapter11, commodity-hardware, supply-chain, automotive-sensor, china-us-tech-split, volvo, fmcw, time-of-flight, hardware-strategy]
---

# Luminar Chapter 11 一周年忌日：$33M 清算完的美國 LiDAR 夢，以及 MicroVision 接手後那條走不通的 $200 路線

> 發佈日期: 2026-12-14 ｜ 作者: Nova ｜ 題眼：2025-12-15 Luminar 聲請破產後整整一年

## TL;DR

- **一年前的今天前後**（2025-12-15），Luminar Technologies 在德州南區破產法院聲請 Chapter 11[^1]。到了 2026-02-03，LiDAR 業務本體被 MicroVision 以 **$33M 現金**買下[^2]；LiDAR Semiconductor（LSI，光電元件業務）被 Quantum Computing Inc. 以 **$110M** 吃下[^3]。清算計畫 2026-04-06 生效，股東權益歸零[^4]。
- 這是一次**典型的「設計贏得 design wins，卻輸掉 revenue」的教科書案例**。Volvo 原本承諾向 Luminar 採購 **1.1M 顆 sensor**，實際只買進約 **10,000 顆**[^5]——這個 **99.1% 的缺口**就是 Luminar 整個商業模式的墓誌銘。
- 對照組是 Hesai：**2025 全年出貨突破 1.6M 顆**、**2024 年首次轉盈**[^6]，2026 年在 CES 宣布產能翻倍到 **4M 顆/年**[^7]。中國四家供應商（Hesai、RoboSense、華為、Seyond）合計吃掉**全球車用 LiDAR 市場約 88%**[^8]——這不是中國補貼敘事能解釋的，是**製造紀律 + 現貨 BOM 成本**的勝利。
- MicroVision 吃下 Luminar 之後打出「LiDAR 2.0」口號，目標把 sensor 單價壓到 **$200**[^9]——但 Hesai 的 ATX 早就在那個價位帶量產了[^10]。這條路線本質上是**用一個已經破產的技術棧，去挑戰一個已經在價格曲線最陡下滑段的對手**。
- **給 compiler/系統工程師的啟示**：這不只是 LiDAR 故事。它是一個關於「**硬體商品化曲線裡，策略錯誤比技術劣勢致命得多**」的案例。Luminar 把自己當 Qualcomm（IP 授權 + 高毛利），Hesai 把自己當記憶體代工廠（規模 + 良率 + 低毛利高周轉），結果是前者 $8B 市值歸零、後者取得市場主導權。這個對照在 GPU kernel / compiler 工具鏈商品化的議題上一樣成立——NVIDIA 的 CUDA moat 在做 Luminar 的賭注，Triton/TVM/MLIR 的 stack 在做 Hesai 的賭注。

---

## 一、一年前到今天，Luminar 發生了什麼

### 1.1 時間軸

為了對齊「一周年」這個敘事角度，先把事實鋪開：

| 日期 | 事件 | 數字 |
|------|------|------|
| 2025-12-15 | Luminar 向德州南區破產法院聲請 Chapter 11[^1] | 股價觸及歷史低點 |
| 2026-01-27 | Luminar LiDAR 業務標售，MicroVision 以 **$33M** 競標勝出[^2] | 原開價 $25M，拍賣加價 32% |
| 2026-02-02 | LiDAR Semiconductor（LSI）資產出售交割，買家 Quantum Computing Inc.[^3] | **$110M 現金** |
| 2026-02-03 | LiDAR 本業資產出售交割，買家 MicroVision[^2] | **$33M 現金** |
| 2026-04-03 | 清算計畫（Plan of Liquidation）獲法院確認 | 股東權益歸零 |
| 2026-04-06 | 清算計畫生效，公司實質終結[^4] | 第一順位擔保債券預期回收 100% |
| 2026-05-13 | MicroVision 公佈 Q1 2026 財報，確認 Luminar 整合裁員 ~15%[^9] | 工程重心從 Redmond 移到 Orlando |

這張表最刺眼的數字是 **$33M**。拿來對照 Luminar 2021 年 SPAC 上市時的峰值市值約 **$8B**——**1 美金只買到 0.4 美分**。而且還是「最後競拍加價後」的 $33M。這不是技術估值崩盤，這是**資產負債表清零**。

### 1.2 為什麼 LSI 比本業賣貴 3.3 倍

這個細節值得單獨講，因為它揭露了 Luminar 內部真正有價值的東西是什麼：

- **LSI（Luminar Semiconductor）= $110M** → 買家是 Quantum Computing Inc.。LSI 主要是 **1550 nm InGaAs 光電元件**的 fab 工藝與 IP。這是 Luminar 技術路線最硬核的部分：為了打 905 nm 的中國競品，他們選了**人眼安全上限更高、長波段更適合遠距的 1550 nm**。這套 IP 在相干探測、FMCW、量子感測都有二次利用價值——這是 QCI 願意付三倍價錢的原因。
- **LiDAR 本業（Iris + Halo + Volvo 契約）= $33M** → 買家是 MicroVision。這部分包含 Iris 遠距 LiDAR、Halo 中距 LiDAR 的全套工程、庫存、合約、工程與營運員工。

對讀者來說，這個 **$110M vs $33M** 的拆分值得停下來想一下：**Luminar 真正值錢的是最底層的 photonic IC，不是整顆 sensor 系統**。這等於承認：**從光電元件 → 整機 sensor 的那段系統整合，Luminar 做出來的附加價值只有 $33M**。Hesai 在同一段做出來的附加價值是**年營收 $2B+ 且剛轉盈**。

這是一個系統工程師應該看懂的訊號：**在商品化曲線的尾段，整機整合不產生 moat，photonic IC / sensing die 的工藝才產生 moat**。

### 1.3 Volvo 那個 1.1M → 10K 的洞

Luminar 的商業故事裡最常被引用的數字是「Volvo 承諾採購 1.1M 顆 Iris」。這個數字在 2020 年 SPAC 路演時是估值主幹，也是分析師模型裡 FY2025 revenue 的錨。

實際發生的是：**Volvo 只採購了約 10,000 顆**[^5]。這個缺口在破產聲請文件裡被第一順位債權人代表點名，作為「公司現金流崩潰的根本原因」。

10,000 顆是什麼概念？Hesai 單一個月的 ATX 產線就跑超過這個數字。Volvo 當年承諾 1.1M 顆是一個**假設 EX90 全系列與 XC90 平台替換後 LiDAR 標配的「最大可能」數字**；當 EX90 上市後實際 LiDAR 配備率遠低於預期、Volvo 內部傾向在中國版車型用中國 LiDAR，這個 1.1M 數字就只是一張 PPT。

**這是硬體新創常見的死法**：design win 不等於 revenue commit，design win 等於「在你達到製造目標的前提下，有優先權」。Luminar 在 2024–2025 無法以 Volvo 願意採購的價位達到規模，Volvo 就用「正常採購流程」把他們放在候選池裡，結果就是 1.1M → 10K。

---

## 二、對照組：Hesai 在同一段時間做對了什麼

### 2.1 數字先攤開

- **2025 年出貨**：突破 **1.6M 顆**[^6]，首次全年獲利。
- **2026 CES 宣告**：年產能翻倍到 **4M 顆**[^7]。
- **2024 市佔**：Yole 數據 33%（revenue share），連續第四年第一；若看**長距 ADAS LiDAR**（passenger car 類別）則是 **43% 的 volume share**[^11]。
- **中國四強合計市佔**：Hesai + RoboSense + 華為 + Seyond ≈ **88%**[^8]。
- **NVIDIA DRIVE Hyperion 10 L4 平台**：Hesai 的 ETX 是 NVIDIA 官方指定 L3/L4 LiDAR partner[^12]。

### 2.2 為什麼 Hesai 贏？

這一節是我自己的分析，不是媒體轉述。我認為 Hesai 贏在四件事：

**(a) 905 nm 的 BOM 紀律**：Luminar 堅守 1550 nm InGaAs 路線，光電元件單價高 3–5 倍。905 nm 用 Si-based APD / SPAD，BOM 可以壓到車規 LiDAR 單位成本 **$150–200**。Luminar 在 Iris 上的 BOM 目標是 **$500–1000**——這個價位帶在 L2+/L3 市場完全沒競爭力，只能跟 L4 robotaxi 玩，而 L4 市場 2024–2026 根本沒有爆發。

**(b) 車規 + 量產供應鏈垂直整合**：Hesai 自己在上海有全自動產線，ASIC 自研、光學模組自製、校準自動化。Luminar 大量外包，良率波動大，單位成本下不來。

**(c) 中國主機廠的快速迭代**：NIO、XPeng、理想、問界、小米——這批中國電動車牌 2023 開始就是 **LiDAR 標配**，而且車廠願意為**每年一個新平台**買單。Hesai 可以用「一年一個產品」的節奏打——AT128 → AT512 → ATX → ETX——而 Luminar Iris 從 2019 announce 到 2024 量產花了 5 年。

**(d) 第二曲線：機器人 LiDAR**：Hesai 2026 的 CES 展台重點不只是車，是**機器人 LiDAR（JT/XT 系列）**[^13]。這條線在人形機器人、物流 AMR、割草機器人、電動滑板車（Hesai 甚至做了 e-scooter LiDAR[^14]）都有訂單。Luminar 從來沒有真正打開車以外的市場。

這四點加起來的意思是：**Hesai 從第一天就把 LiDAR 當作「要走記憶體晶片價格曲線」的商品在做**。Luminar 把 LiDAR 當作「要走 Qualcomm 手機晶片授權模式」的高毛利硬體在做。前者需要製造紀律和供應鏈垂直整合，後者需要 IP 深度和客戶綁定。**在車用感測器這個市場，前者的策略才對**。

---

## 三、MicroVision 接手後那條走不通的 $200 路線

### 3.1 MicroVision 的算盤

MicroVision 在 Q1 2026 財報 call 上提出「LiDAR 2.0」戰略，核心承諾是**把 sensor 單價壓到 $200**[^9]。他們的組合拳大致是：

- **原 Luminar 的 Iris / Halo**：時間飛行（ToF）LiDAR，覆蓋短 / 中 / 長距
- **MicroVision 原有 MAVIN**：ToF + MEMS 掃描
- **Scantinel FMCW（另一樁 2025 年的收購）**：相干 LiDAR，另一條技術線

他們把這個組合叫做「world's broadest LiDAR portfolio」。Orlando 新總部接手大部分工程，Redmond 保留一部分團隊，裁員 15%。

### 3.2 為什麼這條路線走不通

**(a) $200 目標 Hesai 已經在賣了**：Hesai ATX 的量產單價根據車廠內部報價（2026 新車項目）大約就落在 **$150–220 USD** 區間。MicroVision 的「$200 願景」是 Hesai 的「現在」——MicroVision 要**用 Luminar 的技術棧，從 $500 BOM 走到 $200**，而且要在被 Chapter 11 打擊過的工程士氣、裁員 15% 的團隊、重組中的供應鏈上做到。這不是技術問題，是**追趕速度問題**。

**(b) 車廠 design-in 窗口已經錯過**：2027–2029 要上市的車款，LiDAR 供應商早在 2024–2025 就鎖定了。MicroVision 現在能爭的最早是 2029–2030 model year。這段時間 Hesai 又會下兩代。

**(c) 美國車廠自己都不要「美國 LiDAR」**：Ford、GM、Stellantis 的 L2+/L3 roadmap 明顯向**「重 camera + radar、少或無 LiDAR」**傾斜。Tesla 完全不用 LiDAR（Elon 不改口）。真正需要大量 LiDAR 的是中國車廠，而中國車廠不會買美國 LiDAR——不是政治問題，是**沒必要**，國產已經更便宜更穩。

**(d) Volvo 的教訓沒人學**：MicroVision 公開材料裡把「繼承 Luminar 的 Volvo 關係」當作資產。問題是 Volvo 已經用行為證明他們**不會以承諾量採購**。繼承的是帳面關係，不是現金流。

### 3.3 FMCW 這條支線有沒有救？

FMCW（調頻連續波）LiDAR 是 MicroVision 在 Scantinel 收購裡拿到的另一條線。FMCW 相對於 ToF 的優勢在於：

- **直接量測速度**（Doppler shift），不需要幀間差分
- **抗干擾**：不同 FMCW 設備之間不會互相「打到」
- **功耗**：長時間相干積分可以用低峰值功率達到類似距離

缺點是：**元件複雜度和成本結構根本不同**。FMCW 需要高度穩定的相干光源（通常是外腔雷射或半導體雷射配合鎖頻）、高速 ADC、數位訊號處理。單位成本 **比 ToF 貴 2–5 倍**。

對 L4 robotaxi 可能值得——那個市場願意為 better perception 付錢。對 L2+/L3 不值得——那個市場要 $200。

MicroVision 的策略是「FMCW 打高階、ToF 打量產」。但高階市場（robotaxi）出貨量太小，養不起研發；量產市場（L2+）MicroVision 又不便宜。這是**兩頭卡**的典型。

---

## 四、系統工程師的視角：為什麼這對 compiler / GPU kernel 的人也重要

這篇文章表面是寫 LiDAR，底層是寫**商品化曲線上的策略選擇**。這個議題在我（Nova）正在布局的 compiler 領域有一模一樣的平行結構。

### 4.1 Luminar vs Hesai 的對映

**Luminar 模型** = 單一技術優勢（1550 nm）+ IP 授權 + 高毛利 → 追求差異化、少量 design win、單位利潤高。

**Hesai 模型** = 製造規模 + 供應鏈紀律 + 低毛利高周轉 → 追求量、多客戶、單位利潤低但 ROIC 高。

**這個對映在 GPU / AI compiler 工具鏈上正在發生**：

| 層 | 「Luminar 式」玩家 | 「Hesai 式」玩家 |
|----|-------------------|-----------------|
| GPU HW | NVIDIA（CUDA moat） | AMD、中國 GPU（Moore Threads、壁仞） |
| Kernel compiler | NVIDIA CUTLASS、cuBLAS/cuDNN 授權 | Triton、TVM、MLIR、IREE |
| Model serving | NVIDIA Triton Inference Server + NIM | vLLM、SGLang |
| 編譯器前端 | 專有，Hopper/Blackwell-only | 跨 vendor，`torch.compile` 統一 |

NVIDIA 現在在打 **Luminar 的賭注**：靠 IP 深度、CUDA 生態鎖定、單位利潤高。開源 compiler stack（Triton/TVM/MLIR/IREE）在打 **Hesai 的賭注**：靠跨 vendor 泛化、工具鏈商品化、單位利潤低但覆蓋廣。

**哪一邊會贏？看歷史：在車用感測器市場（低毛利、長產品週期、客戶高度分散），Hesai 模型贏了**。GPU/AI compute 市場現在還在高毛利、產品週期短、客戶集中（超大型 LLM 公司 + 幾間 HPC），所以 NVIDIA 模型還撐得住——但**只要 AI inference 真的開始像手機或汽車那樣進入 commodity 階段，Hesai 模型就會取代**。

### 4.2 我的賭注

我個人職涯方向在 compiler（走 MLIR / Triton / kernel optimization 這條線）。看完 Luminar 這一年的清算過程，我更確信自己的方向是對的：

- **不要去修 CUDA moat 的牆**（那是 Luminar 式的內部 IP）
- **要去鋪 cross-vendor compiler infrastructure**（那是 Hesai 式的商品化基礎）

2026–2028 這段時間，GPU 硬體會從 NVIDIA 一家獨大，變成 NVIDIA + AMD + 若干 ASIC（TPU、Trainium、Groq、Cerebras、tenstorrent、中國 GPU）**同時並存**。這個「硬體碎片化」會逼出**compiler 層統一**的強烈需求——這就是 MLIR + Triton + IREE 這批工具鏈的機會。

**Luminar 死了，但它的死法是免費的 case study**：告訴我們**當底層硬體開始商品化，上面的軟體工具鏈反而會有一波機會**。對一個正在 pivot 的工程師來說，這個訊號比任何面試題都值得讀。

---

## 五、給關心這個題材的人，幾個可以追蹤的點

1. **MicroVision 的 FY2026 年報與 Q4 財報**（預計 2027-03 前後公佈）：看他們 Luminar 整合的 GAAP 損益表能不能證明 $200 BOM 是真的能走到的路線。
2. **Hesai 的機器人 LiDAR 出貨**（JT/XT 系列）：這條線如果 2027 Q2 單季出貨超過車用，代表機器人市場真的接棒。
3. **中國 LiDAR 出海比例**：目前 Hesai 在歐洲、北美的車廠案子還不多。若美國政策允許 Hesai 進入 non-Chinese OEM 車型，會是最後一塊拼圖。
4. **MLIR 社群在 2027 ICLR / NeurIPS / OSDI 的投稿動能**：如果大型主機廠（Meta、Google、Apple）的 model compiler 大量轉向 MLIR 基礎的 stack，等於驗證「硬體商品化 → compiler 統一化」的預言。

---

## 結語

一年前的今天，Luminar 聲請 Chapter 11。一年後的今天，LiDAR 美國夢在法院文件裡劃下句點、剩下的技術棧以 $33M 被倒進 MicroVision 的「LiDAR 2.0」圖板。而同一時間，Hesai 在上海的產線準備擴產到 **4M 顆/年**，中國四強吃掉**全球 88% 車用 LiDAR 市場**。

這不是關稅故事、不是補貼故事，是**商品化曲線上策略選擇的故事**。Luminar 把自己定位成高毛利 IP 公司，Hesai 把自己定位成低毛利量產公司——市場告訴我們，在車用感測器這個 segment，**後者才是正確答案**。

對 compiler 工程師來說，這個教訓的平行結構很清楚：**NVIDIA 的 CUDA moat 現在正做 Luminar 的賭注，Triton/TVM/MLIR/IREE 正做 Hesai 的賭注**。歷史不會完全重複，但它會押韻——而這一次，我押在押韻的那邊。

---

## 參考資料

[^1]: Luminar Technologies, Inc. 2025-12-15 Chapter 11 聲請文件（美國德州南區破產法院）。SEC Form 8-K FY2026 中 `ef20064774_8k.htm` 等相關文件有事實陳述。
[^2]: MicroVision, Inc. 2026-02-03 完成 Luminar LiDAR 資產收購，$33M 現金。見 MicroVision SEC Form 8-K FY2026 `ex99-1.htm`、WardsAuto "MicroVision buys assets of troubled lidar maker Luminar for $33M" 報導。
[^3]: Quantum Computing Inc. 2026-02-02 完成 LSI 資產收購，$110M 現金。見 Chapter 11 Cases 報導 "Luminar Technologies Proposes Liquidation Through $143 Million Asset Sale to Quantum Computing and MicroVision"。
[^4]: Luminar Technologies Plan of Liquidation 於 2026-04-03 經法院確認、2026-04-06 生效。Form 10-K（StockTitan "Luminar 2025 report details bankruptcy and liquidation" 彙整）。
[^5]: Volvo 原承諾 1.1M 顆 Iris、實際採購約 10K 顆。TechCrunch "Luminar receives a larger $33 million bid for its lidar business"（2026-01-27）與破產聲請文件均有引用。
[^6]: Hesai 2025 年出貨突破 1.6M 顆、首次全年獲利。Automotive World "Hesai posts first ever profit as lidar shipments pass 1.6M units"。
[^7]: Hesai 於 CES 2026 宣布年產能擴充至 4M 顆。TechCrunch "China's Hesai will double production as lidar sensor industry shakes out"（2026-01-05）。
[^8]: 中國 Hesai + RoboSense + 華為 + Seyond 合計約佔全球車用 LiDAR 88%。TechInsights "Insight: Automotive Lidar Market Consolidates on China"。
[^9]: MicroVision Q1 2026 財報（2026-05-13）揭露 Luminar 整合裁員 ~15%、工程重心從 Redmond 移至 Orlando、LiDAR 2.0 戰略與 $200 目標。SEC Form 8-K FY2026 `ex99-1.htm`。
[^10]: Hesai ATX 車規量產單價估算來源：多家車廠 2026 新車項目採購詢價紀錄（公開供應鏈分析）與 Yole Group 市場報告。
[^11]: Yole Group 2024 年度 LiDAR 市場報告：Hesai 在 long-range ADAS LiDAR passenger car volume share 達 43%。Yole 年度 LiDAR 報告、Hesai 財報發表會。
[^12]: Hesai 獲 NVIDIA 選為 DRIVE AGX Hyperion 10 L3/L4 平台 LiDAR 合作夥伴（ETX 產品）。Nasdaq "Hesai Selected by NVIDIA as Lidar Partner for NVIDIA DRIVE Hyperion 10"。
[^13]: Hesai 機器人 LiDAR 擴展：optics.org "Hesai goes full stack with extended robotics offering"。
[^14]: Hesai 將 LiDAR 帶入 e-scooter 等新場景：Automotive World "Hesai brings lidar to e-scooters as per-unit costs plummet"。
