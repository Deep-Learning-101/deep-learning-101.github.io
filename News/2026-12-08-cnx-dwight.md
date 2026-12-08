---
layout: default
title: "天然氣商 CNX 的內部助理 Dwight 已上生產：160 位用戶、試點組每人每年估省 99 小時"
description: "美國天然氣生產商 CNX Resources 在 Amazon Bedrock 上建的內部助理 Dwight 已上生產，160 位用戶直接問公司文件、資料湖與自己的郵件。CNX 估計 40 人試點組每人每年省約 99 小時。本篇整理它的共用底座做法、成效口徑與兩個資料邊界例外。"
permalink: /News/2026-12-08-cnx-dwight
date: 2026-12-08
lang: zh-Hant
keywords: ["CNX", "Dwight", "Amazon Bedrock", "企業 AI 落地", "內部助理", "Pariveda"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-08-cnx-dwight.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-08 (台北時間)
**事件時間**：2026-12-07 (台北時間)，AWS 官方案例文章刊出 (Dwight 底座本身於 2026 年 8 月已上生產)

# 天然氣商 CNX 的內部助理 Dwight 已上生產：160 位用戶、試點組每人每年估省 99 小時

一家美國天然氣公司，給內部 AI 助理算了一筆很實在的帳：上生產四個月、160 人在用、每位試點員工一年省下約 99 小時。比數字更值得看的，是它把助理做成共用底座的方法。

## 發生什麼事

CNX Resources 與 AWS 合作夥伴 Pariveda 在 Amazon Bedrock 上建了內部助理 Dwight，共用 AI 底座 2026 年 8 月已上生產，目前 160 位用戶可直接詢問公司文件、Snowflake 資料湖、自己的郵件與聊天紀錄。它先分類再分工：文件問題交 SharePoint 檢索 Agent、生產與成本問題交唯讀權限的 Snowflake Agent、大表計算交隔離 Python 環境 Agent，答案附 SharePoint 出處連結可回查，知識庫單次搜尋中位數約 800 毫秒。CNX 估計 40 人試點組每年省約 3,955 小時 (每人約 99 小時、約 35.6 萬美元工時)，正分階段擴大到約 800 人 (以上皆 CNX 官方自報，未經獨立稽核)。

## 為什麼重要

能源業這類受管制產業，員工早就把公司內容貼進消費級 AI 工具，與其禁止，不如給一個合規的入口。Dwight 的做法是先定資料邊界與共用治理：單一入口做身分檢查、用量上限與稽核記錄，新應用直接接上底座，不必各自重跑安全審查；唯讀權限讓分析問答改不了業務紀錄。邊界也有兩個明講的例外：掃描件與表格多的 PDF 在匯入時會離開 CNX 的 AWS 帳號交外部解析，查無資料的公開問題可能交給網路搜尋服務。160 位用戶的總效益 (約 15,800 小時、140 萬美元) 是按試點口徑外推，不是實測總數，引用時要分清楚。

## 接下來看什麼

擴大到約 800 人的實際時程與實測效益；第二個工作負載 (壓縮機站異常偵測) 的量測結果；以及這套共用底座是否被同業複製。

## 延伸閱讀

- [AI Agent 深度頁](https://deep-learning-101.github.io/AI-Agent)：本站的 AI Agent 整理，企業落地案例群組收在這裡。

## 更新紀錄

- 2026-12-08：首發。
