---
layout: default
title: "Mozilla 用 GPT-6 Cyber 三週掃出 146 個 Firefox 漏洞，被掃幾十年的程式碼還沒掃完"
description: "Mozilla 把 OpenAI 的 GPT-6 Cyber 部署進自家漏洞挖掘流程，約三週找到 146 個 Firefox 漏洞，其中 17 個高嚴重度；拿 2023 年修復的高嚴重度漏洞衍生 198 個變體目標，再找到 14 個新漏洞。數字來自 OpenAI 客戶故事，Mozilla 未另行公布同一組計數；GPT-6 Cyber 僅供 Daybreak Red。"
permalink: /News/2026-12-13-mozilla-gpt6-cyber
date: 2026-12-13
lang: zh-Hant
keywords: ["Mozilla", "GPT-6 Cyber", "Firefox", "漏洞挖掘", "AI Agent 安全"]
tags: ["AI快訊", "Cyber"]
image: /images/2026-12-13-mozilla-gpt6-cyber.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-13 (台北時間)
**事件時間**：2026-12-12 (台北時間，OpenAI 客戶故事 2026-12-11 發布)

# Mozilla 用 GPT-6 Cyber 三週掃出 146 個 Firefox 漏洞，被掃幾十年的程式碼還沒掃完

被模糊測試和人工審查掃了幾十年的 Firefox，AI 三週又掃出 146 個漏洞。Mozilla 把 OpenAI 的 GPT-6 Cyber 部署進自家漏洞挖掘流程，約三週找到 146 個漏洞，其中 17 個是高嚴重度。

## 發生什麼事

Mozilla 的流程是這樣跑的：每個掃描目標放進獨立虛擬機，Agent 檢視 Firefox 原始碼，用既有的模糊測試工具驗證疑似漏洞，再產出可重現的測試案例與建議修補。掃描來源包括選定程式碼、新 commit，以及拿已知漏洞模式做變體掃描，並用文件與威脅模型決定優先順序。變體掃描那一手最值得看：拿 2023 年修復的高嚴重度漏洞衍生 198 個變體目標，再找到 14 個新漏洞，其中 3 個高嚴重度。Mozilla 工程師 Brian Grinstead 說，他們 2026 年找與修的漏洞約為 2025 年的八倍，要注意這是整個安全計畫的口徑，不是單一模型的功勞。

## 為什麼重要

成熟程式碼剩下的漏洞，多半需要跨檔案推理與變體聯想，人力掃不過來，這正是 Agent 的甜點區：隔離環境、確定性驗證、第二個 Agent 複核、工程師定版。但有兩個邊界要講清楚。第一，146 這個數字來自 OpenAI 發布的客戶故事，Mozilla 未另行公布同一組計數，修復狀態與釋出時程也未全數說明，不能宣稱已全數修補。第二，GPT-6 Cyber 是受管制模型，僅供核准的 Daybreak Red 組織使用，一般企業拿不到同等模型；可以複製的是流程設計，模型可得性要另外評估，不要把別人的戰績寫成自己的保證。

## 接下來看什麼

Mozilla 是否公布同一組計數與修復進度；變體掃描是否變成常規流程；以及受管制模型之外，一般企業用公開模型複製這套流程能達到幾成效果。

## 延伸閱讀

- [LLM-Guard 深度頁](https://deep-learning-101.github.io/cyber/LLM-Guard.html)：AI Agent 運行時安全與企業資安落地案例的完整整理收在這裡。

## 更新紀錄

- 2026-12-13：首發。
