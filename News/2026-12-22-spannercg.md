---
layout: default
title: "Google 開源 SpannerCG：程式碼先建圖譜，coding Agent 查圖不翻檔案，官方稱 token 最高省 50%"
description: "Google Cloud 開源 Spanner code graph，把 repo 結構索引成可查詢圖譜存進 Spanner，透過 MCP 供 coding Agent 查詢，MIT 授權；官方內部 A/B 稱最高少用 50% token、少 65% 工具呼叫，為最高值非平均。"
permalink: /News/2026-12-22-spannercg
date: 2026-12-22
lang: zh-Hant
keywords: ["SpannerCG", "Google", "MCP", "coding Agent", "開源工具"]
tags: ["AI快訊", "開源工具"]
image: /images/2026-12-22-spannercg.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-22 (台北時間)
**事件時間**：2026-12-19 (美方日期，Google Cloud 開源；台北 12 月 20 日廣泛披露)

# Google 開源 SpannerCG：程式碼先建圖譜，coding Agent 查圖不翻檔案，官方稱 token 最高省 50%

coding Agent 燒錢的地方，常常不是寫程式，是找程式。Google 的解法是先給它一張倉庫地圖。

## 發生什麼事

Google Cloud 於 12 月 19 日 (美方日期) 開源 Spanner code graph (SpannerCG)，把 repo 的語法結構、符號定義、呼叫路徑與跨 repo 相依關係索引成可查詢圖譜，存進 Google Spanner，透過 MCP 供 coding Agent 查詢，MIT 授權。平台團隊在 CI/CD 建索引，開發者只在 Claude Code、Google Antigravity 或 Codex 裝外掛；單機評估可用 Spanner Omni 本地版。Google 稱在大型多檔案開源 repo 的內部 A/B 測試中，使用 SpannerCG 的 Agent 最高少用 50% token、最高少 65% 工具呼叫；Google 同時指出，找程式碼通常占對話回合與 token 預算的 40% 至 60%。

## 為什麼重要

邊界先講清：50% 與 65% 是內部測試的最高值而非平均，測試的 repo 數、模型與 harness 未公布，節省幅度隨程式碼結構與語言而異；軟體免費，但團隊共用版需付費 Spanner Enterprise 執行個體，總成本須把資料庫費用算進去；圖譜反映上次索引的 commit，未提交的本機修改在同步前查不到。舊方法像每個新員工第一天自己翻遍倉庫，新方法是先給他地圖。大型 repo 又大量用 coding Agent 的團隊，這類共享索引值得做成本試算：把 token 節省和資料庫月費放在同一張表，再用自己的 repo 跑一週 A/B。

## 接下來看什麼

社群在其他語言與 repo 規模上的複現數據、索引更新延遲的實測，以及是否支援更多 Agent harness。

## 延伸閱讀

- [發布報導 (引 Google Cloud 部落格)](https://www.egov.mn/en/article/google-open-sources-spannercg-to-cut-ai-coding-agent-token-usage-by-up-to-50percent)：官方說法與內部 A/B 數字來源。
- [Deep Learning 101 知識庫條目](https://deep-learning-101.github.io/AI-Agent#upd-spannercg)：完整規格、場景與查證狀態整理。

## 更新紀錄

- 2026-12-22：首發。
