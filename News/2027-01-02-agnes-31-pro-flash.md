---
layout: default
title: "Agnes 3.1 Pro 與 Flash 權重上架：多模態 MoE 雙款，Pro 授權另有條件"
description: "Agnes AI 12 月 31 日在 Hugging Face 公開 Agnes 3.1 Pro 與 Flash 多模態 MoE 權重，Flash 為 Apache 2.0，Pro 為 Qwen Community License，基準為官方自測。"
permalink: /News/2027-01-02-agnes-31-pro-flash
date: 2027-01-02
lang: zh-Hant
keywords: ["Agnes 3.1", "多模態 MoE", "開放權重", "AI Agent", "工具呼叫"]
tags: ["AI快訊", "開放權重"]
image: /images/2027-01-02-agnes-31-pro-flash.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2027-01-02 (台北時間)
**事件時間**：2026-12-31 (台北時間，權重上架，精確時刻未取得)

# Agnes 3.1 Pro 與 Flash 權重上架：多模態 MoE 雙款，Pro 授權另有條件

Agnes AI 於 12 月 31 日在 Hugging Face 公開 Agnes 3.1 Pro 與 Flash 兩款多模態 MoE 權重：文字、圖片、影片輸入、文字輸出，原生工具呼叫，可選推理強度。精確上架時刻未在一手頁面取得，本則只標日期。

## 發生什麼事

Pro 語言模型約 147B 參數、每 token 激活約 8.3B，另有 51B n-gram embedding 表與 0.45B 視覺編碼器，合計約 198B，上下文設定上限 1,000,000 tokens。Flash 語言模型約 42B、每 token 激活約 4.4B，上下文設定上限 1,048,576 tokens。硬體門檻差異大：Pro 的 BF16 權重 396 GB，約需 345 GB GPU 記憶體；Flash 權重 127.2 GB，約需 84 GB GPU 記憶體。

## 為什麼重要

查證狀態先講清：兩款授權不同，Flash 為 Apache 2.0，Pro 為 Qwen Community License 1.0，特定 Model-as-a-Service 或 AI Work Assistant 商業使用須另取得 Qwen 授權，不能把整包講成 Apache 2.0。上下文數字為設定上限，官方明說並非每一長度與模態組合都已測。基準為官方內部自測、尚未獨立複現：Pro 的 DeepSWE 1.1 為 79.6、GPQA-Diamond 94.42，Terminal-Bench 4.1 為 50.8，在其表列六款中最後；對照組取自各廠官方發布與排行榜，設定不同，不能直接當同場競賽。兩款皆需自訂程式碼與 trust_remote_code，啟用前須審閱程式碼。

## 接下來看什麼

獨立複現結果、長上下文各模態組合的實際表現，以及 Pro 授權條件在商用場景的認定方式。

## 延伸閱讀

- [Pro 模型卡 (Hugging Face)](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro)：參數、授權與權重下載。
- [本站 LLM 深度頁 Agnes 條目](https://deep-learning-101.github.io/Large-Language-Model#upd-agnes-31-pro-flash)：完整查證狀態與硬體門檻。

## 更新紀錄

- 2027-01-02：首發。
