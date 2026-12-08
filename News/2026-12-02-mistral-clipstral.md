---
layout: default
title: "Mistral 開源 Clipstral：1.24B 多模態嵌入模型，圖像、影片、文字共用一個向量空間"
description: "Mistral 於 2026 年 11 月 30 日推出 Mistral Multimodal Embed (代號 Clipstral)，1.24B 參數、Apache 2.0 開源權重，圖像、影片與多語文字落在同一個 1,024 維向量空間，官方基準圖像檢索 80.2、影片檢索 64.0 同級第一。本篇整理規格、基準與限制。"
permalink: /News/2026-12-02-mistral-clipstral
date: 2026-12-02
lang: zh-Hant
keywords: ["Mistral", "Clipstral", "多模態嵌入", "向量檢索", "圖像檢索", "開源模型"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-02-mistral-clipstral.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-11-30，模型與權重公開

# Mistral 開源 Clipstral：1.24B 多模態嵌入模型，圖像、影片、文字共用一個向量空間

企業的媒體庫越堆越大，照片、影片、文件各存各的，要找一段畫面只能靠檔名跟人工標籤，圖像一套編碼器、影片又一套，文字還得另建索引。Mistral 這次開源的嵌入模型把三種內容放進同一個向量空間，一句話就能跨圖像、影片與文字一起搜。

## 發生什麼事

Mistral 在 11 月 30 日推出 Mistral Multimodal Embed，代號 Clipstral，1.24B 參數，Apache 2.0 授權，權重上架 Hugging Face。架構是三塔雙編碼器：409M 視覺 Transformer 以原生解析度與長寬比讀圖 (預設 448 像素)、50M 時空編碼器串起影片的 16 幀、783M 多語文字編碼器處理任意長度文字且無 token 上限，三者輸出同一個 1,024 維 L2 正規化向量，檢索、零樣本分類與去重都變成最近鄰查詢。官方基準方面：在 37 項基準上對照 13 個 4B 以下開源編碼器，圖像檢索 80.2、影片檢索 64.0 皆為同級第一；多語圖像檢索 XM3600 (36 語) 59.7 R@1 為 4B 以下最佳；圖像分類 79.2、影片分類 57.0 則並非全項第一。部署只要單張 NVIDIA H100 或 H200，可放在自家機房或私有雲，資料不用出門。原始資料見 [HF 模型卡](https://huggingface.co/mistralai/mistral-multimodal-embed-1B)。

## 為什麼重要

第一，媒體搜尋不必再維護三套管線：手上有大量照片與影片要建成可搜尋庫的團隊 (媒體、電商、監控、企業檔案)，一句話找畫面、找關鍵片段，不必先對齊再比對。第二，地端部署是它跟雲端搜尋 API 的分水嶺：內部資料不必送出門，也不用付逐次查詢費，想在地端做跨模態 RAG 的系統可以直接評估。第三，限制照實講：影片只看 16 幀短片段，不是長片理解，大模型在部分任務仍占優；所有基準皆 Mistral 自測，尚未獨立複現，引用時請保留這個前提。

## 接下來看什麼

社群獨立複現的檢索成績；它與 Qwen3-VL-Embedding-8B 等較大模型在真實媒體庫上的對照；以及跨模態 RAG 落地案例裡的實際採用情況。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的大型語言模型與嵌入模型整理，本案的完整條目 (架構、基準全表與痛點分析) 收在該頁的 Embedding 章節。

## 更新紀錄

- 2026-12-02：首次發布。
