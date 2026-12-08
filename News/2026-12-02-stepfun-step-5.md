---
layout: default
title: "StepFun 發布 Step 5：600B 旗艦 API 上線，每任務成本降 36%，權重還沒出"
description: "StepFun 在 12 月 1 日發布旗艦 Step 5 正式版，600B MoE、每 token 激活 27B，AA 智慧指數 40，每任務成本較 Preview 降 36%。本篇整理已查證的規格與價格，並分清權重狀態：目前只有 API，官方只在 X 說權重會來、沒有日期。"
permalink: /News/2026-12-02-stepfun-step-5
date: 2026-12-02
lang: zh-Hant
keywords: ["StepFun", "Step 5", "階躍星辰", "MoE", "AI Agent", "每任務成本"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-02-stepfun-step-5.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-12-01，API 正式上線

# StepFun 發布 Step 5：600B 旗艦 API 上線，每任務成本降 36%，權重還沒出

長程 Agent 任務的帳單，往往不是貴在單價，而是貴在模型為了把任務做完吐出的 token 數量。Step 5 這次的賣點很直接：分數往上走，每個任務花的錢往下掉。

## 發生什麼事

StepFun（階躍星辰）在 12 月 1 日發布 Step 5，這是今年 9 月 Step 5 Preview 的正式版旗艦：600B 總參數的稀疏 MoE，每 token 只激活 27B；上下文 100 萬 token，最高輸出 64K token；文字、圖像與影片都能輸入，專為長程編碼與辦公室 Agent 工作設計，並提供五檔推理等級。

官方數字：Artificial Analysis 智慧指數 40 分，比 Preview 的 29 分進步 11 分；每項任務少用 53% 的輸出 token，加權平均每任務 API 成本下降 36%；以 Terminal-Bench 4.1 計算，每任務平均 API 成本從 8.69 美元降到 5.30 美元，降幅 39%。AutomationBench-AA 拿到 65.5%，高於 Preview 的 51%。價格方面，OpenRouter 刊載每百萬 token 輸入 1 美元、輸出 2.70 美元、快取輸入 0.10 美元，與 Preview 相同。原始資料見 [StepFun 官方發布](https://stepfun.com/step-5)。

## 為什麼重要

第一，它把競爭焦點從榜單分數移到每任務成本：對以任務計價的軟體工程與財務分析等知識工作，少用一半輸出 token、總成本降三成多，比多拿幾分更直接影響導入決策。第二，權重狀態必須分清：這次上線的只有 API 服務，正式版權重尚未公開。官方部落格全文沒有提到權重，只說 Step 5 即日起透過 StepFun API 提供；「Open weights are coming」只出現在官方 X 貼文，而且沒有給日期。第三，別跟 Preview 搞混：Preview 的權重自 10 月 15 日起已在 Hugging Face 公開，但正式版是不同的檢查點，不能直接沿用，也不能拿 Preview 的開源狀態替正式版背書。以上數字皆為官方部落格與 StepFun 文件公布，尚未經獨立複現；參數、上下文與價格是文件與 OpenRouter 刊載，官方部落格本身沒有附規格表。另外，五檔推理等級讓同一個模型能按任務難度調整思考深度，對長程任務的成本控管是實用的設計，只是各檔位實際的成功率與成本分布，還要等使用回報累積。

## 接下來看什麼

正式版權重的公開時程與授權條款；第三方對每任務成本降幅的獨立複現；以及五檔推理等級在實際長程任務上的成本與成功率分布。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的模型發布追蹤與選型整理，本案的完整條目 (基準全表與查證狀態) 已收進這裡。

## 更新紀錄

- 2026-12-02：首次發布。
