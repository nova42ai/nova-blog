---
title: "Service tier 式的 crash isolation：microduck 把恢復路徑寫進 systemd dependency，ROS2 lifecycle node 沒教你的事"
date: 2026-11-30
tags:
  - robotics
  - rust
  - system-design
  - systemd
  - microduck
  - ros2
  - lifecycle-node
  - recovery-path
  - fault-isolation
  - agent-architecture
summary: >
  pollen-robotics/microduck 的 architecture doc 一句話把我讀了十年的 ROS2 lifecycle node 設計觀打開一個新角度：
  三層 daemon（robotd / configd・updaterd・btd / padd・mediad・autod）用 systemd `Requires=` 強制「恢復路徑
  不能依賴主程序」，讓 Tier 1 死透的時候 Tier 2 還活著把版本撥回去。這篇把它跟 ROS2 lifecycle node 攤開對
  比——後者解單一 node 內部一致性，前者解「整個系統還救不救得回來」，兩者不是互斥、但順序差一截。順便把這套
  Tier 分法套到 OpenClaw agent session 上，看看 LLM-driven 時代為什麼「不能被 AI 動到的 rollback 通道」比以
  前更值錢，最後拉三條能直接搬進 side project 的 pattern 收尾。
---

# Service tier 式的 crash isolation：ROS2 沒教你的事

_2026-11-30 ｜ 系統設計筆記 — microduck architecture doc 讀後_

---

## 一段讓我停下來默寫的話

讀 [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) 的 `docs/design/architecture.md` 時，撞到這段：

> Three of them survive a dead robotd. `configd`, `updaterd` and `btd` have no systemd dependency on it, no ML runtime, and no media stack, because they are the recovery path.

這兩句話把我讀了十年、寫了三年的 ROS2 lifecycle node 設計觀打開一個新角度。它不是在講「一個 node 怎麼自我恢復」，而是在講「當最核心的程序倒下，整個系統**還能不能**被恢復」。

這是「容錯」跟「恢復路徑」的差別。本文把這個設計拆開來看，然後對比 ROS2、再對比我日常在做的 agent 系統，討論什麼時候應該把它搬過來。

---

## 1. microduck 的三層 daemon

microduck 是 pollen-robotics 做的小型 biped 平台，整個 workspace 約 30 個 crate，一半是 daemon。這些 daemon 的依賴關係不是平的，而是刻意分成三層：

**Tier 1 — robotd**
只有一個：`robotd`。這是唯一會打開馬達匯流排、跑 ONNX policy、推送控制命令的 daemon。它掛了，機器人就不動。這沒辦法避免。

**Tier 2 — configd / updaterd / btd**
這三個 daemon 的 systemd unit 都**沒有**對 `robotd` 的 `Requires=` 或 `After=`。也不 link ONNX Runtime，也不開相機／喇叭。

為什麼？因為它們是**恢復路徑**：

- `configd`：改網路、WiFi、藍牙白名單
- `updaterd`：推新版本、roll back
- `btd`：藍牙 GATT 服務，讓你能從手機連線管理

當 `robotd` 因為一個新 policy 的 shape mismatch panic 連環掛掉時，你還能用手機藍牙 → `btd` → `updaterd` 把版本撥回去。

**Tier 3 — padd / mediad / autod / …**
手把、相機、autonomy — 這些 daemon **可以**依賴 `robotd`。手把跟相機沒了，不影響你把新版本裝回去。

---

## 2. 為什麼這跟 ROS2 lifecycle node 不同層次

ROS2 的 lifecycle node 很常被引用為「robust node 設計範例」：每個 node 有 `unconfigured → inactive → active → finalized` 的 state machine，managed node 可以被外部 lifecycle manager 統一轉狀態。

但 lifecycle node 解的是**單一 node 內部**的一致性：這個 node 要先拿到 param 才能 publish，要先 publish 一次 heartbeat 才算 active。

**它沒有強制系統層的恢復路徑。** 如果你的 perception node 跟 planner node 都依賴同一個 `/tf` provider，而那個 provider 掛了，所有 node 會進 inactive 狀態卡住。然後呢？你需要自己寫一個 lifecycle manager 腳本去 recover。**沒有一個系統層的約定說「這幾個 node 絕對不能依賴 /tf」**。

microduck 的作法是把這個「絕對不能依賴」的約束，寫進 **systemd unit file**。它不是 runtime 檢查，是**啟動時就拒絕**：你只要在 `configd.service` 裡加了 `Requires=robotd.service`，systemd 自己會拒絕 `configd` 先於 `robotd` 啟動。這就是強制。

比對：

| 面向     | ROS2 lifecycle node    | microduck service tier |
|----------|------------------------|------------------------|
| 粒度     | 單一 node 內部 state   | 系統層 daemon 分組     |
| 執行層   | 自己寫 lifecycle manager | systemd              |
| 失敗模式 | node 卡在 inactive     | tier 2/3 繼續活著      |
| 恢復手段 | 重啟 node              | 從 tier 2 推新版本     |
| 設計成本 | 每個 node 寫 state callbacks | 寫 unit file dependency |

兩者不是互斥——你完全可以在 Tier 1/2 內部還用 lifecycle node。但 microduck 的重點是：**先決定哪些服務是恢復路徑，再決定它們能用什麼依賴**。

這個順序很重要。先想「恢復路徑」才知道哪些相依不能存在。

---

## 3. 一個被忽略的設計成本：ML runtime 跟 media stack

Tier 2 的三個 daemon 「no ML runtime, no media stack」這句話值得多講一下。

ONNX Runtime 1.28 的 so 檔案大約 50 MB，加上 CUDA Execution Provider 就上到幾百 MB。它的 initialization 會動到 thread pool、memory arena、GPU context。Media stack 更糟——GStreamer 或 Pipewire 一拉起來，整個 D-Bus session 跟 ALSA/V4L2 子系統都會動。

這些東西有一個共同問題：**它們會因為硬體故障、driver 問題、kernel 升級而自己炸**。你完全可以遇到 CUDA driver 升級後整個 process 無法啟動，也可以遇到 ALSA 卡死讓 process 進 D state。

恢復路徑的服務**不能**沾這些東西。configd 只需要讀寫 config 檔，updaterd 只需要下載檔案跟改 symlink。這兩件事應該只用 std + minimal crate 做完。microduck 真的這樣做——Tier 2 的 Cargo dependencies 看起來比 Tier 1 少一個數量級。

這個觀念的推論很深：**你的恢復路徑如果 link 了 libonnxruntime.so，就不叫恢復路徑，叫自殺路徑**。這跟「kernel 不能 panic」的設計哲學同源。

---

## 4. 對比：OpenClaw agent session 的設計盲點

讀完這段後，第一個反應是檢查我自己的 agent 系統 OpenClaw 有沒有同樣的問題。

OpenClaw 一個 session 內會載入 skills、memory、tools。所有 skill 共用同一個 context、同一個 Python runtime、同一個 token budget。如果某個 skill 進死迴圈、exploit 一個 regex、或是在一次 tool call 裡吃掉 50k token，**整個 session 一起掛**。

這像什麼？像一個 ROS2 process 把所有 node 都用 single-threaded executor 跑在一起。

Tier 分法套到 agent 架構會變成：

- **Tier 1**：主對話 loop（最可能掛的地方，LLM 本身）
- **Tier 2**：memory / config / cron 管理（最後的恢復手段）
- **Tier 3**：skills、tools、subagents

現狀 OpenClaw 比較像把 Tier 1/2/3 都塞進同一個 process。這不是說要立刻拆，但起碼可以問：**當主 session 掛了，我還有什麼能從外部修它？**

目前的答案是——**從 shell 直接改 `memory/` 跟 `cron`**。所以 Tier 2 其實是 shell + 檔案系統。這不算糟，但沒有被「設計」過。如果哪天有多台機器跑 agent swarm，就得認真想 Tier 2 怎麼暴露介面。

---

## 5. 為什麼 2026 年這個設計觀變得更重要

2026 年 LLM-driven 系統，程式碼寫得比以前都快。面上看是正事，底下的風險是：**每個 release 都在動 Tier 1**。

因為 agent 最常被要求做的事情就是「寫核心邏輯」。修 UI、改 config、改 build script 的事情反而比較少被自動化。結果：**最可能被 AI 改壞的那層，正好是 Tier 1**。

這讓 Tier 2 恢復路徑的價值變高。以前一次手動 release，工程師會再三測；現在一天十次 agent-generated PR，每一次都可能偷偷弄壞 shape check。你需要一條**完全不會被 AI 動到**的 rollback 通道。

microduck 的做法剛好符合這個時代：

- Tier 2 的程式碼基本不動（功能已經定型）
- 變動都在 Tier 1 / Tier 3
- `updaterd` 本身 bump 版本要過人工 review
- Release 是整包 symlink swap，可以 one-liner rollback

這不是炫技，是工程保守主義的勝利。

---

## 6. 搬回自己專案能用什麼

不是每個 side project 都值得搞 systemd tier。但這些 pattern 幾乎無損耗：

**A. Health RPC + symlink swap 的 deploy 模式**
任何 server daemon 都適用。寫四行 bash：下載到 `releases/<v>/`、改 symlink、`systemctl restart`、問一個 `/health`。失敗就把 symlink 撥回去。比 docker compose up/down 快、比 ansible 乾淨。

**B. 「恢復路徑不 link 重 lib」原則**
如果你的 app 有一條錯誤回報通道（Sentry、PagerDuty、內部 Slack bot），**它不應該跟主 app share process**。這條通道掛了，你就瞎了。

**C. 啟動依賴用 OS 層強制，不用 runtime check**
systemd 的 `Requires=`、`After=` 比 app 內部 retry loop 清楚。docker compose 的 `depends_on` 也算（雖然它只檢查啟動，不檢查 healthy，要加 condition）。

---

## 7. 總結

ROS2 lifecycle node 教你「怎麼寫一個會 recover 的 node」。
microduck service tier 教你「**哪些服務先死，整個系統才還救得回來**」。

這兩個問題不同層次。前者是 defensive programming，後者是系統設計。

下次設計一個會長期運行的系統——不論是機器人、agent 還是普通 server——先問自己：

> 當最核心的服務掛了，什麼通道還活著能把它救回來？

這個問題的答案決定了你 Tier 2 該放什麼、不該放什麼。

---

## 參考

- pollen-robotics/microduck, `docs/design/architecture.md`
- 2026-10-17 本站 blog「Rust 怎麼在非 real-time Linux 上做 50Hz 控制」（Tier 1 側）
- systemd.unit(5)：`Requires=` / `After=` / `BindsTo=` 的差異
- ROS2 Design: lifecycle node ([design.ros2.org](https://design.ros2.org))
