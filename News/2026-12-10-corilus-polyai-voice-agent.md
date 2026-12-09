---
layout: default
title: "比利時基層醫療平台 Corilus 用語音 Agent 取代電話選單：等候時間降一半"
description: "比利時最大基層醫療軟體平台 Corilus 把傳統電話語音選單換成 PolyAI 的多語言對話 Agent，直接接進臨床工作流程，平均來電等候時間降 50%，每月處理逾 1 萬通電話。本篇整理落地做法、實測成效與可抄的架構。"
permalink: /News/2026-12-10-corilus-polyai-voice-agent
date: 2026-12-10
lang: zh-Hant
keywords: ["Corilus", "PolyAI", "語音 Agent", "醫療 AI", "IVR", "GDPR", "企業 AI 落地"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-10-corilus-polyai-voice-agent.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**作者**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-10 (台北時間)
**事件時間**：2026-12-08 (台北時間)，PR Newswire 新聞稿發表於台北時間 20:04

# 比利時基層醫療平台 Corilus 用語音 Agent 取代電話選單：等候時間降一半

病人打電話來，不用再按鍵選單。比利時最大基層醫療軟體平台 Corilus 把傳統 IVR 換成多語言語音 Agent，平均等候時間降了一半。

## 發生什麼事

Corilus 把傳統電話語音選單換成 PolyAI 的多語言對話 Agent，直接接進臨床工作流程：幫病人預約、緊急需求升級，全程講病人自己的語言，佛萊明語、多種荷蘭方言、法語、英語都行。通話跑在 PolyAI 歐盟區的 NVIDIA GPU 上 (NVIDIA NIM 加 Triton 推論層)，回應不到一秒，符合 GDPR 與歐洲醫療資料規範；每通電話的洞察回饋進 Corilus 的 CareConnect 平台。成效 (皆 PolyAI 官方新聞稿公布，未經獨立稽核)：平均來電等候時間下降 50%；目前每月處理逾 10,000 通電話，計畫擴至每月約 100,000 通。

## 為什麼重要

歐洲基層醫療前台人力嚴重短缺，電話打不進來、病人等不到回應。值得學的不是語音模型多厲害，是落地的順序：先把語言、合規、回應速度三個硬條件談清楚，再讓助理接進臨床工作流程。通話資料留在歐盟區、回應低於一秒，是醫療、客服、公共服務等「電話量大、語言多、合規嚴」場景可直接抄的架構。未公布的數字 (接通率變化、病人滿意度、成本節省) 不要自行推論。

## 接下來看什麼

每月處理量從 1 萬通擴到 10 萬通的時程；接通率與病人滿意度數字是否公布；其他受監管場景是否跟進。

## 延伸閱讀

- [AI Agent 深度頁](https://deep-learning-101.github.io/AI-Agent#upd-corilus-polyai)：本站的 AI Agent 整理，企業落地案例群組收在這裡。

## 更新紀錄

- 2026-12-10：首發。
