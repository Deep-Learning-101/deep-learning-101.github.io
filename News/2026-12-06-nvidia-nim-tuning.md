---
layout: default
title: "NVIDIA NIM 調校：不換模型只改設定，吞吐單項最高約 2 倍、平均 1.39 倍"
description: "NVIDIA 公布 NIM 自動調校成果，只動推論執行期設定，37 個模型、58 組組合的每 GPU 吞吐幾何平均提升 1.39 倍，單項最高 2.01 倍。本篇整理調校方法、對照組口徑與三組幾乎無增益的組合。"
permalink: /News/2026-12-06-nvidia-nim-tuning
date: 2026-12-06
lang: zh-Hant
keywords: ["NVIDIA NIM", "推論加速", "vLLM", "投機解碼", "KV 快取", "吞吐"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-06-nvidia-nim-tuning.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-06 (台北時間)
**事件時間**：2026-12-05 01:49 (台北時間)，NVIDIA 技術部落格發布

# NVIDIA NIM 調校：不換模型只改設定，吞吐單項最高約 2 倍、平均 1.39 倍

開源模型上線後，效能往往卡在執行期設定沒調好，人工逐項調要花數週。NVIDIA 公布 NIM 的自動調校成果：模型與精度都不動，只改設定，37 個模型的吞吐幾何平均提升 1.39 倍，單項最高約 2 倍。

## 發生什麼事

NVIDIA 在技術部落格公布 NIM 調校成果，做法是一套量測把關的自動化迴圈：AI Agent 根據先前的基準數據提出設定假設，確定性排序演算法挑出最多五個不衝突的候選，做成設定補丁後在 Hopper 與 Blackwell 實機上跑分，通過才寫進 NIM 2.1.6 版的官方設定檔。測試固定權重、檢查點、精度、GPU 型號與數量、上下文長度，只動執行期設定，對照組是同一模型跑預設的開源引擎設定 (以 vLLM 配方為主)，延遲上限卡在平均 token 間延遲 20 毫秒、首 token 10 秒以內。原始資料見 [NVIDIA 技術部落格](https://developer.nvidia.com/blog/how-nvidia-nim-tuning-delivers-2x-throughput-for-open-models/)。

成績方面 (皆 NVIDIA 官方公布，尚未獨立複現)：37 個模型、58 組模型加 GPU 組合，幾何平均增益 1.39 倍；單項最高是 Gemma 4 26B A4B IT 在單張 H200 上 2.01 倍，Llama-3.1-8B-Instruct 在 GB300 NVL72 上 1.96 倍，Nemotron 3.5 Lightning 30B 在單張 B200 上 1.88 倍，GPT-OSS-120B 在單張 B200 上 1.82 倍。但不是每組都有感：Nemotron 3 Nano (B200)、Nemotron 3.5 Content Safety (H200)、Mistral Small 4 (H200) 三組與預設差距在 3% 以內，等於幾乎沒動。

## 為什麼重要

第一，口徑要先講清：2 倍是單項最高，整體平均是幾何平均 1.39 倍，兩個數字要一起看，只引用 2 倍會高估。第二，對已在用 NIM 部署開源模型的團隊，2.1.6 版設定檔可以直接當起點，省下逐項手調 KV 快取精度、批次上限、CUDA graph 與投機解碼的時間。第三，限制照實講：對照組是預設開源引擎設定，不是其他商業推論服務；增益因模型與硬體而異，有些組合預設值已接近最佳；調校設定檔裝在 NIM 微服務裡出貨，不是獨立開源程式碼，能獨立複現的是 NVIDIA 開源的 Dynamo AIPerf 基準工具。

## 接下來看什麼

團隊用 Dynamo AIPerf 以自家真實流量重跑的結果 (官方測試流量為 Agent 工作負載約 64K 輸入、400 輸出 token，多輪對話約 8K 輸入、1,000 輸出 token)；更多模型與 GPU 組合的增益分布；以及這套自動調校迴圈是否開放給 NIM 使用者自跑。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的 LLM 與推論工具整理，本案的完整條目 (方法、基準全表與痛點分析) 也收在這裡。

## 更新紀錄

- 2026-12-06：首發。
