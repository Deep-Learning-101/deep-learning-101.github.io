---
layout: default
title: "Dataflow Group 把證照核驗交給四個 Agent：關鍵決策留給真人，案件處理成本降 52%"
description: "杜拜證照核驗公司 Dataflow Group 委由 NTT DATA 旗下 Zero&One 建置四個跑在 Amazon Bedrock AgentCore 上的 Agent，重複查驗自動化、關鍵決策由真人審查員把關，AWS 公布案件處理成本下降 52%。本篇整理分工模式與未公布的數字。"
permalink: /News/2026-12-02-dataflow-zero-and-one
date: 2026-12-02
lang: zh-Hant
keywords: ["Dataflow Group", "Zero&One", "NTT DATA", "Bedrock AgentCore", "證照核驗", "AI Agent"]
tags: ["AI快訊", "企業落地"]
image: /images/2026-12-02-dataflow-zero-and-one.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-11-29，AWS 公布夥伴能力認證並點名本案

# Dataflow Group 把證照核驗交給四個 Agent：關鍵決策留給真人，案件處理成本降 52%

專業證照核驗是典型的量大又不能出錯的工作：每件都要向發證機構逐項查真偽，案件一多就得加人，成本與時間跟著案件數線性膨脹。這家杜拜公司的做法是把重複查驗交給 Agent，但有後果的決策一律留給真人拍板。

## 發生什麼事

AWS 在 11 月 29 日公布 Forward Deployed Engineering 夥伴能力認證，點名 Dataflow Group 的落地案例：NTT DATA 旗下的 Zero&One 為其建置四個 Agent，跑在 Amazon Bedrock AgentCore 上，負責向發證機構查核學歷、就業與執照紀錄等重複性工作，人類審查員在關鍵決策點把關。Dataflow Group 自 2007 年起做第一手來源核驗 (Primary Source Verification)，至今已核驗逾 660 萬筆證照，橫跨 200 多個國家與地區、16 萬多家發證機構，全球有 12 個辦公室、1,500 多名內部專家。AWS 公布的成效是案件處理成本下降 52%。

## 為什麼重要

第一，人機分工的切法值得抄：Agent 做重複事、人在關鍵點拍板，正是高度監管場域敢把流程交給 Agent 的前提。第二，52% 這個數字要照口徑讀：它是 AWS 公布的客戶案例數字，未經獨立稽核，量測方法與期間未公布；更要緊的是，AWS 沒有公布 Agent 處理的案件量、準確率與錯誤率，52% 是成本數字，不是品質數字，不能直接推論核驗品質同步提升。第三，適用範圍廣：金融、醫療、教育、政府等需要大量重複查驗、又不能放掉人工決策權的場域，都能對照這個模式評估自家流程。

## 接下來看什麼

Dataflow Group 或 AWS 是否補公布準確率與案件量等品質指標；同類核驗業者跟進採用 Agent 的案例；以及 Bedrock AgentCore 在監管場域的更多落地與稽核做法。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的 AI Agent 整理，本案的完整條目收在該頁 AI-Agent 章節的企業落地案例群組。

## 更新紀錄

- 2026-12-02：首次發布。
