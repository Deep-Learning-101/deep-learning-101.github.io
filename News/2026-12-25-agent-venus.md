---
layout: default
title: "Agent-Venus 開源兩款 Agent 模型，把權限邊界做進訓練"
description: "螞蟻集團 inclusionAI 12 月 23 日晚間釋出 Agent-Venus-125BA6B 與 35BA3B，基準皆團隊自測，兩款授權不同。"
permalink: /News/2026-12-25-agent-venus
date: 2026-12-25
lang: zh-Hant
keywords: ["Agent-Venus", "AI Agent", "權限治理", "開源模型"]
tags: ["AI快訊", "模型發布"]
image: /images/2026-12-25-agent-venus.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

整理：Deep Learning 101 (AI 協作整理)
編修：TonTon Huang Ph.D.
**首次發布**：2026-12-25 (台北時間)
**事件時間**：2026-12-23 晚間 (台北時間，廣泛報導)

# Agent-Venus 開源兩款 Agent 模型，把權限邊界做進訓練

Agent 能力越強，越怕它越權亂碰。螞蟻集團 Venus 團隊在 Hugging Face 的 inclusionAI 組織下釋出兩款多模態 MoE Agent 模型，賣點不是更聰明，而是把權限邊界做進訓練：授權範圍內完成跨應用流程，越界動作與越權資料存取要擋下。

## 發生什麼事

125BA6B 以 Qwen3.8-Flash-Next 為底、125B 總參數 6B 啟用，採 Qwen Community License 1.0；35BA3B 以 Qwen4-35B-A3B 為底、35B 總參數 3B 啟用，採 Apache 2.0，上下文 256K。兩者面向工具呼叫、檔案讀寫、瀏覽器與桌面應用操作。團隊自測 20 項能力基準等權平均，125BA6B 為 68.2、35BA3B 為 64.3；10 項行為安全基準平均 85.6 與 81.6。

## 為什麼重要

查證狀態先講清：全部基準為團隊模型卡自測，未獨立複現；AuthBench 上攻擊成功率反而高於各自底模，權限預測領先不等於抗攻擊領先。safetensors 中繼資料的參數總數與模型卡標示不一致，採用時以實際檔案為準。團隊明說端到端 GPU 推理尚未驗證，專案頁互動示範為腳本演示。兩款授權不同，不可一律講成 Apache 2.0，125B 版商用前須讀 Qwen Community License 條款。

## 接下來看什麼

第三方複現、端到端推理驗證，以及權限邊界在真實企業權限情境下的越界測試結果。

## 延伸閱讀

- [Hugging Face 權重 inclusionAI/Agent-Venus-125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B)：模型卡與權重。
- [本站 AI-Agent 深度頁](https://deep-learning-101.github.io/AI-Agent#upd-agent-venus)：完整條目與查證口徑。

## 更新紀錄

- 2026-12-25：首發。
