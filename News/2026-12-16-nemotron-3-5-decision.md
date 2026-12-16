---
layout: default
title: "NVIDIA 首款決策模型不寫一個字，18 毫秒回你機率：Agent 的小判斷為什麼不再叫大模型"
description: "NVIDIA 發布首款決策模型 Nemotron 3.5 Decision：8.5B 開放權重、不生成文字，給狀態、問題與選項直接回機率，Decision Index 中位延遲約 18 毫秒。夥伴基準抓到 59/66 個隱藏提示注入，約 89% 攔截率不是全抓，繁體中文尚無公開評測。"
permalink: /News/2026-12-16-nemotron-3-5-decision
date: 2026-12-16
lang: zh-Hant
image: /images/nemotron-3-5-decision-news.png
keywords: ["Nemotron 3.5 Decision", "NVIDIA", "決策模型", "Decision Model", "AI Agent", "判斷層", "提示注入", "OpenMDW"]
tags: ["AI快訊", "決策模型"]
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-16 (台北時間)
**事件時間**：2026-12-15 美國時間 NVIDIA 發布

# NVIDIA 首款決策模型不寫一個字，18 毫秒回你機率：Agent 的小判斷為什麼不再叫大模型

AI Agent 每一步都伴隨大量小判斷：用哪個工具、這個動作安不安全、要不要升級給真人。過去這些判斷交給大模型推理再寫一段文字，又慢又貴，程式還得從文字裡解析出是或否，更不知道模型有多確定。NVIDIA 的第一顆決策模型把這件事整個換掉：不寫一個字，直接回你每個選項的機率。

![Nemotron 3.5 Decision 每次決策中位延遲約 18 毫秒](/images/nemotron-3-5-decision-news.png)

## 發生什麼事

NVIDIA 於 2026 年 12 月 15 日美國時間發布 Nemotron 3.5 Decision，是該公司第一款決策模型。運作方式是給三樣東西：狀態 (作為證據的文字或 JSON，例如客服工單或預計執行的動作)、問題、有限的選項 (清單選擇、是／否或有序評分)，模型一次讀完，直接回每個選項的機率，完全不生成文字。低信心的判斷，應用程式可以自動交給更大的模型或真人。

它有兩種模式：快速模式狀態只讀一次、同一輪答完所有問題，適合資安防護這類延遲敏感場景；精準模式 (預設) 每個問題都把狀態重讀一次，讓模型依問題重點解讀證據，長文本時特別有效。規格上是 8.5B 稠密模型，底座為 Mistral 的 Ministral 3，源自 NVIDIA 的 Nemotron-Labs-Diffusion-8B 研究模型，採雙向注意力，128K 上下文，單一請求最多 512 個問題、每題最多 256 個選項，訓練資料逾 1,900 萬筆，多為合成或開源資料。

授權採寬鬆的 OpenMDW 1.1，權重開放：BF16 版約 17GB 可地端執行，NVFP4 版約 7.09GB 但需要支援 FP4 的 Blackwell GPU。取得管道包含 Hugging Face、build.nvidia.com 免費端點、OpenRouter、NIM，以及 vLLM、SGLang、llama.cpp 本地執行。託管端點走 `/v1/systemone`，問題型別與 System One 的 noul 格式相同，已經在用那套介面的團隊換模型名就能接。

![Nemotron 3.5 Decision 重點整理](/images/nemotron-3-5-decision.png)

## 為什麼重要

先看速度的口徑：獨立榜單 Decision Index 上，它在單張 RTX PRO 6000 的中位延遲約每次決策 18 毫秒，是 5B 到 10B 級距最快的；同級距分數更高的模型都更慢，比它快的都小得多、分數也明顯較低。EXO Labs 的 local.ai 基準在 DGX Spark 上也把它放在速度與準確度的前緣。

資安場景的數字來自 NVIDIA 公布的夥伴測試，各家用各自的資料集、不可交叉比較：Thoughtworks 的銀行助理基準中，它抓到 66 個隱藏提示注入裡的 59 個、客戶輸入敏感資料 72 個全數辨識，每則訊息完整檢查 0.48 秒，同樣檢查交給推理模型要 14.2 秒；CrowdStrike 微調後分流資安偵測，準確度相對提升 15%、運算量約五分之一；Harvey 表示它在法律安全檢查的誤報最少；SAP 的發票流程 4,062 筆保留測試答對 98.7%。後訓練增幅同樣可觀，Docusign 文件分類 F1 從 66.5 拉到 82.2。

保留事項講清楚：59/66 是約 89% 攔截率，不是全抓，漏掉的那 7 個正是護欄設計要補的洞；夥伴數字是廠商公布、尚未獨立複現；繁體中文表現目前沒有任何公開評測，台灣場景導入前要用自己的題庫先測。這顆模型的定位也不是取代大模型，而是判斷層：高頻、有界、答案選項有限的小決策先過它，低信心再升級。背景值得注意，決策模型這個類別 2026 年 9 月中才出現，10 月底已占 OpenRouter 全部請求量超過 20% (以 token 或花費計占比小很多)，流量先到了，NVIDIA 這顆補上的是開放權重加地端可跑這條路。決策模型家族與護欄判斷層的完整整理，見 [AI Agent 開發指南](https://deep-learning-101.github.io/AI-Agent#upd-nemotron-3-5-decision) 與 [LLM 安全護欄](https://deep-learning-101.github.io/cyber/LLM-Guard.html#system-one)。

## 接下來看什麼

看三件事。第一，繁體中文與台灣在地場景的實測：注入攔截、敏感資料辨識、工具路由在中文題庫上掉多少，決定它能不能進台灣企業的護欄。第二，後訓練的實際門檻：官方公開 NeMo AutoModel 與 PyTorch 訓練流程，企業用自有標籤微調的成本與增幅是否如夥伴數字所示。第三，系列走向：NVIDIA 表示下一步將納入 Nemotron 4 系列，並探索把自迴歸模型與決策模型合併成單一架構，讓模型自己決定何時快速決策、何時長推理。

## 延伸閱讀

- [NVIDIA 技術部落格：Nemotron 3.5 Decision Brings Fast, Accurate Decisions to AI Agents (2026-12-15)](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/)
- [TechOrange：NVIDIA 首款決策模型 Nemotron 3.5 Decision 登場 (2026-12-16)](https://techorange.com/2026/12/16/nvidia-nemotron-decision-model-for-agents/)
- [build.nvidia.com：Nemotron 3.5 Decision 8B 模型頁與免費端點](https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b)

## 更新紀錄

- 2026-12-16：首次發布。
