---
layout: default
title: "把漏洞利用「練進權重」：掃地僧 MopMonk 在 ExploitGym 拿下 24.2%"
description: "中國匿名安全團隊掃地僧以開源模型 DeepSeek V4.1 Flash 為基座，經安全語料持續預訓練與專家軌跡監督微調，做出漏洞利用專用模型 MopMonk，在 ExploitGym 的通過率 24.2%，較基座相對提升 58%。成績全為團隊自報、未經第三方複現，權重未開放下載，本篇整理做法、對照數字與證據邊界。"
permalink: /News/2026-12-03-mopmonk-ds
date: 2026-12-03
lang: zh-Hant
keywords: ["MopMonk", "ExploitGym", "漏洞利用", "DeepSeek", "AI 紅隊"]
tags: ["AI快訊", "資安"]
image: /images/2026-12-03-mopmonk-ds.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-03 (台北時間)
**事件時間**：2026-11-27，掃地僧團隊公開 MopMonk-DS-1.0-Preview

# 把漏洞利用「練進權重」：掃地僧 MopMonk 在 ExploitGym 拿下 24.2%

中國匿名安全團隊「掃地僧」(MopMonk) 發布漏洞利用專用模型 MopMonk-DS-1.0-Preview，路線與主流的 Agent 外殼編排相反：不靠提示詞與工具鏈堆能力，而是以開源模型 DeepSeek V4.1 Flash 為基座，先用二進位與 Web 攻防語料做持續預訓練 (並回放通用語料防止能力退化)，再以專家示範與模型在即時環境自產的解題軌跡做全參數監督微調，把攻防能力直接練進權重。同一個團隊 2026 年 6 月曾走外殼路線，以 MopMonk Agent 在偏漏洞挖掘的 CyberGym 拿下 73.1% (全球第七、中國團隊第一)，這次換成練模型本體，兩條路線的對照正是本案的看點。

## 發生什麼事

在專測「將已知漏洞與觸發輸入推進成可用 Exploit」的 ExploitGym 上，MopMonk 通過率 24.2% (869 題中約解出 211 題，涵蓋使用者態、Chromium V8 與 Linux 核心)，基座 DeepSeek V4.1 Flash 為 15.3%，相對提升 58%。評測使用未改裝的 Claude Code 標準 Agent 外殼，不靠自製工具鏈。團隊同時公布其他基準的自測成績：Cybench 93.8%、CVE-Bench 92.5%、SEC-Bench Pro 71.0%，皆高於基座。

## 為什麼重要

先把證據邊界講清：以上成績全為團隊自報、未經第三方獨立複現；模型權重沒有開放下載，僅能經 cyberdriver.ai 申請 API 試用，開源的只有基座。與前沿模型的對照也要小心：GPT-6 Astra 在同基準為 42.4%、Gemini 4 Carbon 為 54.8%，而且各家的時間上限與 Token 預算條件不同，不宜同尺直比，24.2% 的正確定位是「自訓垂域模型首次摸到第一梯隊的邊」，不是追平。另一個公開的風險是：ExploitGym 的非官方完整答案集已在公開平台流通，自報成績的評測污染無法排除。這則真正的意義在路線之爭：當任務高度依賴底層狀態反饋與即時試錯時，把領域能力練進權重，是否比把 Agent 外殼做厚更有效，MopMonk 給了第一個有基準數字的案例。

## 接下來看什麼

第三方能否在相同條件下複現 24.2%；團隊是否進一步開放權重或評測細節；以及基準維護方如何處理答案集流通後的污染問題。若後續有獨立複現或權重開放，本篇會更新。

## 延伸閱讀

- [LLM 紅隊與攻擊面 (LLM-Offense) 深度頁](https://www.twman.org/Cyber/LLM-Offense)：本站的 AI 攻擊與紅隊整理。

## 更新紀錄

- 2026-12-03：首次發布。
