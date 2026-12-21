---
layout: default
title: "Anthropic 宣布封鎖預訓練研究，開源社群用「MIT + 禁用 Claude」授權反擊"
description: "Anthropic 共同創辦人 Sam McCandlish 於 2026 年 12 月 18 日宣布，從下一代 Opus 起 Claude 將封鎖大語言模型預訓練相關請求；封鎖尚未生效。開源社群隔日發布 MITNC-1.0 授權反擊，法律效力未經法院驗證。"
permalink: /News/2026-12-22-anthropic-pretraining-block
date: 2026-12-22
lang: zh-Hant
keywords: ["Anthropic", "Claude", "預訓練", "MITNC", "開源授權"]
tags: ["AI快訊", "產業與職涯"]
image: /images/2026-12-22-anthropic-pretraining-block.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-22 (台北時間)
**事件時間**：2026-12-18 (台北時間，Anthropic 宣布；MITNC 授權 12 月 19 日發布)

# Anthropic 宣布封鎖預訓練研究，開源社群用「MIT + 禁用 Claude」授權反擊

賣 AI 的公司，開始決定你能用 AI 研究什麼了。Anthropic 宣布封鎖預訓練研究，開源社群一天內用一份授權文件反擊。

## 發生什麼事

12 月 18 日，Anthropic 共同創辦人 Sam McCandlish 發文宣布：從下一代 Opus 模型起，Claude 將公開封鎖與大語言模型預訓練有關的請求，涵蓋預訓練資料、tokenizer、模型架構、最佳化器與 scaling，不分模型大小、對所有使用者預設生效。被擋的請求會顯示出來，在 Anthropic 應用裡自動退回較舊的 Claude 模型，API 開發者可選擇加入。一般程式開發、非 LLM 的機器學習 (如金融模型、推薦系統、防詐工具) 不受影響，多數強化學習與 kernel 工作暫時不擋，但官方明說未來可能擴大。更關鍵的是第二層：Anthropic 自承自 Claude Fable 5.2 起，已調整公開模型的訓練方式，讓公開模型在 AI 研發能力上不要明顯超越 Opus 5.5；自家內部研究模型不受任何限制。理由是 compute multiplier：讓同等能力模型用更少晶片訓練出來的演算法突破，一旦公開就瞬間擴散。反擊在一天內出現：12 月 19 日，GitHub 組織 The Shop 發布 MITNC-1.0 授權 (MIT + NO CLAUDE)，給全世界 MIT 的自由，唯獨排除 Anthropic 及其關係企業、員工與爬蟲使用程式碼、文字與資料集訓練或評測模型。這份授權在 Hacker News 衝上約 1,466 分、GitHub 單日新增約 8,418 顆星 (皆為 12 月 20 日快照)。

## 為什麼重要

邊界先講清：封鎖尚未生效，要等下一代 Opus 發布；MITNC 是非標準授權，法律效力未經法院驗證，對 fork 自他人 MIT 程式碼的專案不能擅自改授權；熱度數字為快照，之後會變。白話講，像一間圖書館宣布：你們可以進來讀書，但不能研究怎麼蓋圖書館；蓋館的學問只有我們自己能用。讀者們的回應是：那我們寫的書，你也不准看。對把研發流程押在單一供應商模型上的團隊，這是供應商隨時改規則的活教材：合約要談能力變更的通知期，關鍵工作流保留第二供應商或地端模型備援，不要等被擋才發現沒有退路。

## 接下來看什麼

下一代 Opus 發布時封鎖的實際範圍與誤擋率、其他模型供應商是否跟進，以及 MITNC 授權是否被大型開源專案採用或引發法律爭議。

## 延伸閱讀

- [Anthropic 官方公告](https://www.anthropic.com/news/expanding-safeguards-ai-research)：封鎖範圍與理由的官方說明。

## 更新紀錄

- 2026-12-22：首發。
