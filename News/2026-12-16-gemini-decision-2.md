---
layout: default
title: "與 NVIDIA 同日出招：Google Gemini Decision 2 聽錄音、看影片直接給機率，300 億次判斷是規模證據還是行銷數字"
description: "Google 發布第二代決策模型 Gemini Decision 2，與 NVIDIA 首款決策模型同日登場：原生多模態輸入直接回選項機率，AA 決策指數 79 分並列榜首，Decisions API 累計逾 300 億次判斷。閉源 API，資料須送 Google 雲端，繁體中文尚無公開評測。"
permalink: /News/2026-12-16-gemini-decision-2
date: 2026-12-16
lang: zh-Hant
image: /images/gemini-decision-2-news.png
keywords: ["Gemini Decision 2", "Google", "決策模型", "Decision Model", "AI Agent", "判斷層", "多模態", "Decisions API"]
tags: ["AI快訊", "決策模型"]
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-16 (台北時間)
**事件時間**：2026-12-15 Google 發布

# 與 NVIDIA 同日出招：Google Gemini Decision 2 聽錄音、看影片直接給機率，300 億次判斷是規模證據還是行銷數字

2026 年 12 月 15 日，兩家巨頭同日交出決策模型：NVIDIA 發布首款 Nemotron 3.5 Decision，Google 則推出第二代 Gemini Decision 2。這個類別 9 月中才出現，三個月後已經是巨頭正面交鋒的戰場。兩顆的形狀正好互補，NVIDIA 賣開放權重與地端，Google 賣規模與多模態。這篇看 Google 這顆。

![Gemini Decision 2：Decisions API 累計逾 300 億次判斷 (Google 公布)](/images/gemini-decision-2-news.png)

## 發生什麼事

Gemini Decision 2 是 Google 第二代決策模型，閉源 API、沒有權重可下載。運作方式與同類模型一致：給輸入與固定問題，直接回每個選項的機率，不逐字生成文字。題型分三種：noul (是非)、choice (選擇)、score (依評分準則打分)，與 System One、NVIDIA 決策模型同構，已經在用那套問題格式的團隊幾乎不用改介面。單次請求最多 1,000 道題，輸入加問題合計上限 256K token，共用輸入只計費一次。

它與同日對手最大的差別是原生多模態：文字、圖片、音訊、影片、PDF 都能直接判。客服通話錄音不用先轉成文字，就能評服務品質、查合規、做案件分流；Agent 執行點擊前可以先驗證畫面狀態；長合約與 Agent 歷史紀錄可以一次跑幾十道合規與評分檢查；搜尋與 RAG 系統也能用它重排序檢索結果。價格維持第一代：每百萬輸入 token 0.1 美元，輸出 token 免費，AI Studio 有免費額度，Google Cloud 透過 Gemini for business 公開預覽，另支援 OpenRouter、LangChain、LiteLLM 等框架。

![Gemini Decision 2 重點整理](/images/gemini-decision-2.png)

## 為什麼重要

數字先分口徑。效能面，Google 公布它在 Artificial Analysis 決策指數拿 79 分，與 Fastino 的 GLiDE v1.3 並列榜首，比第一代高 13 分，API 端到端延遲降到 120 到 170 毫秒；進步最大的是多步驟推理、256K 長上下文、評分準則、多語言與原生多模態任務。榜單是 Artificial Analysis 的，但分數與延遲是 Google 公布的口徑，尚未獨立複現。

規模面是它最強的一張牌：Google 公布 Decisions API 自 2026 年 11 月上線以來，內部團隊與外部開發者已完成逾 300 億次判斷，YouTube 已用於推薦系統的內容品質評估，Google Shopping 用於優先篩選可靠且價格具競爭力的商品報價。這代表決策模型在 Google 內部不是展示專案，而是正式環境的基礎設施，300 億次這個量級本身就是採用證據，只是口徑仍由 Google 自己定義與公布。

保留事項講清楚：閉源 API 代表資料必須送進 Google 雲端，地端部署與資料不出境的場景直接不適用，這正是同日 NVIDIA 開放權重那顆的市場；繁體中文專項表現目前沒有公開評測，台灣場景導入前要用自己的題庫先測，本站亦未實測。兩顆放一起看，判斷層的選型軸已經成形：一邊是託管 API 的規模與多模態，一邊是開放權重的地端與可後訓練，企業要先回答的是資料能不能出境。決策模型家族的完整整理，見 [AI Agent 開發指南](https://deep-learning-101.github.io/AI-Agent#upd-gemini-decision-2) 與 [LLM 安全護欄](https://deep-learning-101.github.io/cyber/LLM-Guard.html#system-one)。

## 接下來看什麼

看三件事。第一，繁體中文與台灣在地場景的實測：客服錄音判讀、合規檢查、工具路由在中文題庫上的表現，決定它能不能進台灣企業的正式流程。第二，與同日 NVIDIA 開放權重模型的正面對照：同題庫、同門檻下，託管 API 的準確率與延遲是否值得資料出境的代價。第三，介面收斂：noul、choice、score 三種題型已被三家採用，決策模型的 API 形狀正在變成事實標準，後續看誰先把校準機率與門檻治理做成可稽核的標準配備。

## 延伸閱讀

- [Google 官方部落格：Gemini Decision 2: A frontier decision model (2026-12-15)](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/)
- [iThome：Google 推出多模態決策模型 Gemini Decision 2，強化任務分流與工具選擇 (2026-12-16)](https://www.ithome.com.tw/news/181393)
- [同日對照：NVIDIA 首款決策模型 Nemotron 3.5 Decision 快訊](https://deep-learning-101.github.io/News/2026-12-16-nemotron-3-5-decision)

## 更新紀錄

- 2026-12-16：首次發布。
