---
layout: default
title: "MiniCPM-o 5.5 開放權重：全雙工影音模型可自架，Apache 2.0 可商用"
description: "OpenBMB 12 月 29 日晚間公開 MiniCPM-o 5.5 權重，35B-A3B 全雙工影音 Agent 結束只有託管 API 的階段，權重與程式碼皆 Apache 2.0。"
permalink: /News/2026-12-30-minicpm-o-55-weights
date: 2026-12-30
lang: zh-Hant
keywords: ["MiniCPM-o 5.5", "OpenBMB", "全雙工", "開放權重", "Apache 2.0"]
tags: ["AI快訊", "開放權重"]
image: /images/2026-12-30-minicpm-o-55-weights.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-30 (台北時間)
**事件時間**：2026-12-29 23:14 前後 (台北時間，權重公開；模型 API 版 12 月 23 日已發布)

# MiniCPM-o 5.5 開放權重：全雙工影音模型可自架，Apache 2.0 可商用

全雙工影音模型先前多半只能用託管 API，資料得送出自家機房。OpenBMB 於台北時間 12 月 29 日 23:14 前後公開 MiniCPM-o 5.5 權重，結束 12 月 23 日 API 發布以來只有託管服務的階段，這次的新事件是權重開放，不是模型首發。

## 發生什麼事

MiniCPM-o 5.5 為 35B 總參數、每 token 約啟用 3B 的 MoE，持續接收音訊與影片串流，同時說話、推理並呼叫工具，不必等使用者講完才開始處理。BF16 權重 16 個分片合計約 71.9 GB，另有 GPTQ、AWQ 與 GGUF 量化版，vLLM-Omni、SGLang-Omni 與 llama.cpp-omni 部署指南同步公開。權重與程式碼皆 Apache 2.0，商用不需另行申請。

## 為什麼重要

查證狀態先講清：基準為官方自報，尚未獨立複現。官方公布 Omni-StreamingEval 76.6、Full-Duplex-Bench v1.5 86.4、工具使用 Pass@1 60.0%，同一份材料也承認 OmniInteract 54.4%，落後對照組的 65.2%，不是每一項都領先。端側記憶體與延遲數字同樣來自官方材料，即時影音串流的記憶體占用高於權重檔案本身，自架前應以自家串流實測為準。與同期多款全雙工模型的社群授權相比，Apache 2.0 是本則最乾淨的一點。

## 接下來看什麼

量化版在單卡上的實際延遲與記憶體占用、第三方複現的串流基準，以及客服、遠端協助等場景的自架導入案例。

## 延伸閱讀

- [Hugging Face 權重](https://huggingface.co/openbmb/MiniCPM-o-5_5)：MiniCPM-o 5.5 開放權重與模型卡。
- [GitHub 倉庫](https://github.com/OpenBMB/MiniCPM-o/tree/main)：程式碼與部署指南。
- [本站 Speech 深度頁](https://deep-learning-101.github.io/Speech-Processing)：語音與即時對話模型整理。

## 更新紀錄

- 2026-12-30：首發。
