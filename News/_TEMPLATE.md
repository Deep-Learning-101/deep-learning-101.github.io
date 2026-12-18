<!--
短稿範本。本檔檔名以底線開頭，Jekyll 不會建置它，僅供複製使用。

用法：複製本檔到 News/ 底下，檔名用 YYYY-MM-DD-english-slug.md，
把 permalink、date、title、description 換成該事件的值，正文照骨架填。

規則：
一、事件發生後 24 至 48 小時內上線；一個月二到四篇，只收夠大的事件。
二、同一事件有後續發展：改同一篇、在文末更新紀錄加上時間，不另開新文、不改網址。
三、date 欄位必填，結構化資料的 datePublished 靠它；內文更新不用改 date，寫進更新紀錄即可。
四、標題要誠實，不下標過頭 (Discover 的基本要求)；內文標點全形，不用長破折號。
五、文末延伸閱讀必填，連回對應的深度頁 (LLM、RAG、Speech、CV、Cyber 等)。
六、image 欄位必填：主圖寬至少 1200px、16:9、內容相關的真實圖片（不要 logo 或純文字圖），這是 Google Discover 大圖預覽的前提；全站模板已設 max-image-preview:large。
-->

---
layout: default
title: "(事件標題：誰做了什麼，一句話講完)"
description: "(一百字內：發生什麼事、為什麼重要、本篇會追蹤到什麼程度。)"
permalink: /News/YYYY-MM-DD-slug
date: YYYY-MM-DD
lang: zh-Hant
keywords: ["關鍵字一", "關鍵字二"]
tags: ["AI快訊"]
image: /images/YYYY-MM-DD-slug.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：YYYY-MM-DD HH:MM (台北時間)

# (事件標題)

(一句話結論：這件事最重要的一點是什麼。)

## 發生什麼事

(事實層：誰、何時、發布或發生了什麼、關鍵數字與規格，附原始來源連結。)

## 為什麼重要

(判讀層：跟之前的狀況比變了什麼、影響誰、不是什麼。顧問角度可以放這裡，一小段就好。)

## 接下來看什麼

(未定案的部分、待驗證的宣稱、下一個觀察點與時間。)

## 延伸閱讀

(必填：依主題連回對應的長期深度頁，讓短稿流量導向常青內容。對照表：
LLM 模型發布或排行榜 → /Large-Language-Model；
推論框架或部署 → /Blog/vLLM-Ollama-SGLang-LLaMAcpp，硬體與 VRAM → /Blog/LLM-VRAM-Hardware-Guide；
RAG 或 Embedding → /RAG；
語音 ASR／TTS → /Speech-Processing；
AI Agent 或 MCP → /agent；
電腦視覺 → /Computer-Vision；
資安護欄 → /cyber/LLM-Guard。
至少連一篇，錨文字寫深度頁標題或主題，不要寫「點此」。短稿裡有長期價值的數字（基準、價格、授權），回補對應深度頁並在其更新快訊留連結回本篇。)

- [(深度頁標題)](https://deep-learning-101.github.io/(深度頁路徑))

## 更新紀錄

- YYYY-MM-DD HH:MM：首次發布。
