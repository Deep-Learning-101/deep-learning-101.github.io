---
layout: default
title: "Nemotron-Labs Cascade-3 上架：30B/3B coding Agent 近百萬環境專訓，開放權重進內網"
description: "NVIDIA 於 2026 年 12 月 18 日在 Hugging Face 上架 Nemotron-Labs Cascade-3，約 31.6B 總參數、每 token 約 3B 啟動，官方自測 Terminal-Bench 2.1 為 85.3；授權為 OpenMDW 1.1，權重約 63GB。"
permalink: /News/2026-12-22-nemotron-cascade-3
date: 2026-12-22
lang: zh-Hant
keywords: ["Nemotron", "Cascade-3", "NVIDIA", "coding Agent", "開放權重"]
tags: ["AI快訊", "模型發布"]
image: /images/2026-12-22-nemotron-cascade-3.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-22 (台北時間)
**事件時間**：2026-12-18 (台北時間，NVIDIA 上架 Hugging Face)

# Nemotron-Labs Cascade-3 上架：30B/3B coding Agent 近百萬環境專訓，開放權重進內網

地端 coding Agent 一直有個尷尬：小模型太弱，大模型只能上雲、資料出不了門。NVIDIA 這顆是衝著企業內網來的。

## 發生什麼事

NVIDIA 於 12 月 18 日在 Hugging Face 上架 Nemotron-Labs Cascade-3，約 31.6B 總參數、每 token 約 3B 啟動的 MoE 模型，context 設定 1,048,576 token，OpenMDW 1.1 授權。它由 Nemotron-3-Nano-30B-A3B-Base 後訓練，方法為 Cascade RL 加多領域 on-policy 蒸餾，訓練環境擴到近 100 萬個，涵蓋軟體工程、終端機操作、前端 coding、資安與 3D 創作。官方公布 Terminal-Bench 2.1 為 85.3，接近 Qwen4-35B-A3B 的 85.7；NL2Repo 55.6 為表中最高，SWE Verified 75.7、CyberGym 74.5。弱項也明確：HLE 無工具僅 15.4，知識型問答不是它的主場。

## 為什麼重要

邊界先講清：所有分數為 NVIDIA 自報，對照模型數字取自各家報告、評測設定不一，技術報告尚未發布；授權是 OpenMDW 1.1 而非 Apache 或 MIT，商用前須讀條款；BF16 權重約 63GB，官方只測過 H100、H200 與 GB200，消費級顯卡未驗證。它不是聊天模型，是幹活的模型：金融與製造客戶的內網 coding 和資安演練，單張伺服器 GPU 以 vLLM 服務，支援 mini-swe-agent、Claude Code、OpenCode 與 OpenHands 等 harness。提案時把授權條款和硬體門檻寫清楚，先拿客戶的 repo 實測再談導入。

## 接下來看什麼

NVIDIA 技術報告是否發布、第三方複現分數，以及量化版在較小 GPU 上的可用性。

## 延伸閱讀

- [Hugging Face 模型卡 (OpenMDW-1.1 權重)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)：官方說明、權重下載與基準表來源。
- [Deep Learning 101 知識庫條目](https://deep-learning-101.github.io/Large-Language-Model#upd-nemotron-cascade-3)：完整規格、場景與查證狀態整理。

## 更新紀錄

- 2026-12-22：首發。
