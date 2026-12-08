---
layout: default
title: "InternLM 開源 Sage-Interaction：9B 全雙工語音模型，前台說話、後台辦事"
description: "上海 AI 實驗室 InternLM 開源 Sage-Interaction，9B 參數、Apache 2.0，建在 MiniCPM-o 4.5 之上，以前台後台分工解掉全雙工對話卡住的痛點，官方 FD-Bench v1.5 平均 80.73 為對照八個模型第一。本篇整理已查證的規格、數字與限制。"
permalink: /News/2026-12-02-sage-interaction
date: 2026-12-02
lang: zh-Hant
keywords: ["Sage-Interaction", "InternLM", "全雙工語音", "MiniCPM-o", "語音 Agent"]
tags: ["AI快訊", "語音"]
image: /images/2026-12-02-sage-interaction.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-11-23，程式碼與權重開源

# InternLM 開源 Sage-Interaction：9B 全雙工語音模型，前台說話、後台辦事

全雙工語音模型有個老毛病：講話的時候就聽不見，碰到要查資料、跑工具的任務，整段對話停在那裡等，聽起來像當機。Sage-Interaction 的解法很直接：把負責說話的和負責辦事的拆成兩個角色。

## 發生什麼事

上海 AI 實驗室 InternLM 團隊在 11 月 23 日開源 Sage-Interaction：9B 參數的全雙工多模態互動模型，建在 MiniCPM-o 4.5 之上，串流音訊與影像進來、即時語音出去，邊聽邊說、不用等對方講完。關鍵設計是前台後台分工：前台語音模型一直講著話、維持對話不斷線，需要動腦或動工具的任務就委派給後台模型，結果回來再自然接進對話；被打斷了會停下來重想，短應聲後能接續，背景雜音也不會打斷節奏。官方數字：全雙工基準 FD-Bench v1.5 平均 80.73，在對照的八個模型裡第一，開源與閉源同場比較；輪替延遲 1.29 秒；日常委派任務 Daily Delegation 80.47 F1、報時任務 Time Speak 85.96 F1。程式碼與權重皆 Apache 2.0，Hugging Face 與 ModelScope 皆可下載，單張 GPU 就能跑即時語音展示。

## 為什麼重要

第一，前台說話、後台辦事的分工是可以直接抄的架構：想做能隨時打斷、又能真的把事辦完的語音 Agent (客服、語音助理、車載對話)，不必再讓單一模型同時扛對話節奏和任務執行。第二，Apache 2.0 開源權重讓想在地端自架全雙工語音、不想走閉源 API 的團隊多了一個選項。第三，限制照實講：基準皆 InternLM 自報，尚未獨立複現；多方對話裡的社交判斷仍是弱項 (talking-to-others 子項 61.00)；展示環境要 Linux、支援 BF16 的 NVIDIA GPU、Python 3.12 與 CUDA 12.8，門檻不低。

## 接下來看什麼

第三方獨立複現與社群部署實測；它在 Duplex-MPE 這類多人場景評測裡的交叉成績；以及前台後台分工在真實客服場景的落地案例。

## 延伸閱讀

- [語音處理 (Speech Processing) 深度頁](https://deep-learning-101.github.io/Speech-Processing)：本站的全雙工語音與即時對話整理，本案的完整條目 (架構、基準與痛點分析) 之後也會收進這裡。
- [Sage-Interaction 模型卡 (Hugging Face)](https://huggingface.co/internlm/Sage-Interaction)

## 更新紀錄

- 2026-12-02：首次發布。
