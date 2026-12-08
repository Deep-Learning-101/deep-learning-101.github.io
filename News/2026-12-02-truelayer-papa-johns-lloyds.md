---
layout: default
title: "英國首筆 Agent 扣帳付款完成：AI 幫顧客點披薩，直接從銀行帳戶扣款不用卡號"
description: "TrueLayer 與 Papa Johns 在 FCA 沙盒完成英國首筆由 AI Agent 執行的 Pay by Bank 付款：點餐 Agent 下單後直接從顧客的 Lloyds 帳戶扣款，靠銀行 VRP API 與顧客自設上限把關。本篇整理試點做法與限制，成效皆 TrueLayer 官方自報。"
permalink: /News/2026-12-02-truelayer-papa-johns-lloyds
date: 2026-12-02
lang: zh-Hant
keywords: ["TrueLayer", "Papa Johns", "Pay by Bank", "AI Agent", "開放銀行", "VRP"]
tags: ["AI快訊", "企業落地"]
image: /images/2026-12-02-truelayer-papa-johns-lloyds.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-11-26，試點付款完成並於監管展示會報告；11 月 27 日新聞稿發布

# 英國首筆 Agent 扣帳付款完成：AI 幫顧客點披薩，直接從銀行帳戶扣款不用卡號

AI Agent 幫你購物，最後一哩一直卡在付款：卡號不能交給 Agent 保管，結帳跳回去自己輸卡又失去了自動化的意義。這次英國的試點示範了另一條路，付款權限不放在 Agent 手上，而是由銀行端設限把關。

## 發生什麼事

TrueLayer 在 11 月 27 日宣布，與 Papa Johns、Lloyds、NatWest 在英國金融行為監管局 (FCA) 的 Supercharged Sandbox 完成試點：Papa Johns 的點餐 Agent 幫一位真實顧客下單九個迷你瑪格麗特披薩，款項直接從顧客已連結的 Lloyds 銀行帳戶扣除，全程不經卡號、不碰帳號密碼。關鍵機制是銀行端的變動定期付款 (VRP) API 首度用於 Agent 付款：顧客先做一次授權並自設單筆與每月上限，Agent 只能在上限內扣款，超限就扣不到；付款前，顧客還要在自己的銀行 App 裡核准。試點成果已於 11 月 26 日的監管展示會向 FCA 與業界報告，這是英國第一筆由 AI Agent 完成的扣帳付款。

## 為什麼重要

第一，這是 Pay by Bank 第一次與 AI Agent 結合，證明 Agent 商務的付款關可以不靠卡號解開。第二，分工清楚：銀行設限、顧客授權、Agent 只在授權範圍內動手，盜刷與責任歸屬有框架可循，做 Agent 購物、訂閱扣款與帳單代付的團隊可以直接對照。第三，限制照實講：這是沙盒裡的一筆試點交易，不是已向所有顧客開放的服務，也沒有公開上線時程；相關成效皆 TrueLayer 官方自報，未經獨立稽核，銀行的上限金額也未公布。這案的價值在模式驗證，不在規模。

## 接下來看什麼

VRP 用於 Agent 付款是否擴大到更多銀行與商家；FCA 同週公布的 AI 購物助理監管期待如何落成正式規則；以及 TrueLayer 與 Papa Johns 有沒有正式上線時程。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的 AI Agent 整理，本案的完整條目收在該頁 AI-Agent 章節的企業落地案例群組。

## 更新紀錄

- 2026-12-02：首次發布。
