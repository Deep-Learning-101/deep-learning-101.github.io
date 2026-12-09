---
layout: default
title: "開源語音轉文字，繁體中文沒有現成答案"
description: "Nemotron 3.5 Transcribe 與 Cohere Transcribe 2 / Nano 怎麼選？中文數字一次對照；查了一圈，沒有任何一項公開評測針對繁體中文，台灣實測顯示兩款預設都輸出簡體。"
permalink: /News/2026-12-10-asr-transcribe-traditional-chinese
date: 2026-12-10
lang: zh-Hant
image: /images/asr-transcribe-news-20261210.png
keywords: ["語音轉文字", "ASR", "Nemotron", "Cohere Transcribe", "繁體中文", "OpenCC"]
tags: ["AI快訊", "語音處理"]
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-10 (台北時間)
**事件時間**：2026-10-28 (Nemotron 3.5 Transcribe 發布)、2026-12-07 (Cohere Transcribe 2 / Nano 發布)、2026-12 (台灣實測)

# 開源語音轉文字，繁體中文沒有現成答案

兩款開源語音轉文字模型先後報到：NVIDIA 的 Nemotron 3.5 Transcribe 主打批次消化大量錄音，Cohere 的 Transcribe 2 / Nano 主打輕量快速上線。但多查了一圈之後，最值得先講的不是誰的錯誤率低一點，而是一個兩家都沒回答的問題：繁體中文怎麼辦？

![開源語音轉文字對照：Nemotron 3.5 vs Cohere Transcribe 2 / Nano](/images/asr-compare-20261210.png)

## 發生什麼事

Nemotron 3.5 Transcribe 於 10 月 28 日發布，總參數 300 億、活化 43 億的混合專家架構，定位是處理大量已錄製音檔的批次基礎設施，不是即時串流工具。英文錯誤率 5.33%，開放模型第一；講者辨識錯誤率 18.26%，全榜第一；單張 RTX PRO 6000 不到 3 分鐘就能處理 100 小時音檔。印度醫療微調案例把錯誤率從 30.8% 降到 11.8%。

Cohere Transcribe 2 / Nano 於 12 月 7 日以 Apache 2.0 開源，2B 旗艦與 450M 輕量版同一架構，支援 14 種語言，新增詞級時間戳與去除口頭詞的 clean 模式。英文錯誤率 2B 4.39%、Nano 5.22%；OpenRouter 每小時約 0.09／0.03 美元。但它只是轉錄引擎，不是會議系統：沒有講者分離、原生串流、自訂詞彙表與翻譯。

## 為什麼重要

中文數字要分開看。朗讀測試上，Nemotron 中文 CER 約 8.62%，Cohere 2B 6.84%、Nano 8.83%，差距不大；但一進多講者中文會議，Nemotron 的 AliMeeting 高達 34.95% cpCER，會議紀要直接用會很吃力。中英夾雜又是另一個戰場：SwitchLingua 上 Cohere 2B 是 7.05%，Nano 是 14.91%，差兩倍，選 Nano 之前要先想清楚音檔裡有多少英文。

最關鍵的是繁體中文。所有中文評測用的都是簡體參考文本（FLEURS、AISHELL-1），沒有任何一項公開評測針對繁體中文。台灣實測更直接：同一段台灣音檔，Cohere 與 WhisperX 預設都輸出簡體，Cohere 的 14 種語言裡根本沒有繁體選項，要繁體只能事後接 OpenCC 轉換，專有名詞還是得人工校對。

## 接下來看什麼

選型結論很清楚：要批次消化大量錄音加講者辨識，選 Nemotron；要輕量快速上線，選 Cohere 2B，不要選 Nano。不管選哪一家，驗收一定要拿自己的台灣錄音測人名、金額、日期跟否定句，看校稿時間有沒有真的變少，這才是換工具的標準。至於繁體中文，在官方拿出繁體評測之前，OpenCC 後處理加人工校對就是現實的工作流。

## 延伸閱讀

- [語音處理深度整理](https://deep-learning-101.github.io/Speech-Processing)
- [Cohere Transcribe 2 模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [NVIDIA Nemotron 3.5 Transcribe 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
- [台灣實測：Cohere vs WhisperX 同一段台灣音檔 (Medium)](https://medium.com/@lawrens.pai/cohere-transcribe-2-vs-whisperx-same-taiwanese-audio-one-less-tool-7067d5578c2f)
- [David AI 21 語評測](https://benchlm.ai/voice-benchmarks/dai-asr-i18n)

## 更新紀錄

- 2026-12-10：首次發布。
