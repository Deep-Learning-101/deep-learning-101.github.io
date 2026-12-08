---
layout: default
title: "Nokia、NVIDIA 與 T-Mobile 在體育場跑通 AI-RAN：機器人感知 276 毫秒，快雲端近一倍"
description: "Nokia、NVIDIA 與 T-Mobile 在 12 月 1 日公布 AI-RAN 實地試點：洛杉磯 Dignity Health 體育場的同一張商用 5G 網路同時跑通訊與 Physical AI 應用。Serve Robotics 實測邊緣感知延遲 276 毫秒，對雲端 502 毫秒。本篇整理試點內容與查證口徑。"
permalink: /News/2026-12-02-nokia-nvidia-t-mobile-ai-ran
date: 2026-12-02
lang: zh-Hant
keywords: ["AI-RAN", "Nokia", "NVIDIA", "T-Mobile", "Physical AI", "邊緣運算", "5G"]
tags: ["AI快訊", "企業落地"]
image: /images/2026-12-02-nokia-nvidia-t-mobile-ai-ran.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-12-01，官方新聞稿公布實地試點成果

# Nokia、NVIDIA 與 T-Mobile 在體育場跑通 AI-RAN：機器人感知 276 毫秒，快雲端近一倍

電信網路過去只負責傳資料，AI 應用要落地，每個場館、每座工廠都得自己再建一套邊緣運算。這次試點驗證的是另一條路：通訊與 AI 工作負載共用同一張商用網路與同一套加速運算基礎設施。

## 發生什麼事

Nokia、NVIDIA 與 T-Mobile 在 12 月 1 日公布 AI-RAN 里程碑：在洛杉磯 AEG 的 Dignity Health 體育場（LA Galaxy 主場），於 T-Mobile 的同一張商用網路上跑真實的 Physical AI 應用，從先前的第一通 AI-RAN 通話推進到實際場域驗證。分工上，Nokia 提供 AI-native anyRAN 軟體，NVIDIA 提供 Aerial RAN Computer、Metropolis、VSS Blueprint 與 Cosmos Reason，T-Mobile 提供商用網路，場館由 AEG 營運。

場內有兩個應用已在跑。第一個是 Vaidio 的 Vision AI：看即時攝影機畫面，計算停車位占用與車流、發出安全警示，並支援自然語言影片搜尋；資料留在場館內處理，不做人臉辨識。第二個是 Serve Robotics 的互動機器人：在場邊跟球迷聊天、玩運動 trivia，它的感知模型 NVIDIA Cosmos 3 Nano 直接跑在場館邊緣的 AI-RAN 上。Serve 公布的實測數字是：同一顆 GPU 上，Cosmos 3 Nano 回傳視覺感知在 AI-RAN 邊緣只要 276 毫秒，送雲端資料中心要 502 毫秒，快了將近一倍。原始資料見 [Nokia 官方新聞稿](https://www.globenewswire.com/news-release/2026/12/01/3412670/0/en/nokia-and-nvidia-validate-ai-ran-for-real-world-physical-ai-applications-with-t-mobile.html)。

## 為什麼重要

第一，這是 AI-RAN 從實驗室與通話展示，走到真實場館、真實應用的實地試點（field trial）：同一套基礎設施同時扛通訊與 AI 工作負載，電信商多了一個把網路變成 AI 平台來賣的具體案例。第二，延遲數字說明邊緣運算的價值不在口號：機器人感知從 502 毫秒降到 276 毫秒，互動體驗是兩個等級。第三，口徑照實講：276 毫秒對 502 毫秒是 Serve 自家實測，未經獨立稽核；這也只是一座場館的試點，不是全網商用。除延遲之外，停車營運改善幅度、部署成本、定價模式與後續擴大規模都沒有公布，商業模式尚未驗證，不能只看一組延遲數字就推論全面落地。

## 接下來看什麼

試點會不會擴大到更多場館與城市；電信商端 AI-RAN 的定價與商業模式何時公布；以及停車、安防等應用能不能補上延遲之外的量化成效。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的企業落地案例收在 LLM 頁的企業落地專區，本案的完整條目 (參與廠商、量化成效與查證狀態) 已收進這裡。

## 更新紀錄

- 2026-12-02：首次發布。
