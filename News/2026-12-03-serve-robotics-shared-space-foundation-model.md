---
layout: default
title: "Serve Robotics 幫 2,000 台外送機器人換腦：端到端導航模型上線，遠端介入少三分之一"
description: "Serve Robotics 在 12 月 2 日宣布 Shared-Space Foundation Model 上線：2,000 多台人行道外送機器人的導航從手寫規則換成端到端學習模型，早期成果是遠端監控介入減少約三分之一、擁擠路段速度提升逾五成。本篇整理已查證的落地範圍、成效口徑與限制。"
permalink: /News/2026-12-03-serve-robotics-shared-space-foundation-model
date: 2026-12-03
lang: zh-Hant
keywords: ["Serve Robotics", "Shared-Space Foundation Model", "外送機器人", "Physical AI", "端到端", "企業落地"]
tags: ["AI快訊", "LLM"]
image: /images/2026-12-03-serve-robotics-shared-space-foundation-model.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-03 (台北時間)
**事件時間**：2026-12-02，官方新聞稿發布 (台北時間 20:30)

# Serve Robotics 幫 2,000 台外送機器人換腦：端到端導航模型上線，遠端介入少三分之一

人行道外送機器人最貴的成本不是車，是人：路況一複雜，就得遠端監控人員接手，車隊愈大、人力成本愈高。這次 Serve Robotics 直接把整支車隊的導航換成一個端到端學習模型，而且公布了介入率與速度這兩個直接連到單位成本的數字。

## 發生什麼事

Serve Robotics (Nasdaq: SERV) 在 12 月 2 日宣布 Shared-Space Foundation Model 上線，開始在全車隊鋪開。這個模型讀光達與攝影機、判斷行人意圖、即時調整路徑，取代原本的手寫導航規則。車隊規模是真的在跑：2,000 多台機器人在洛杉磯、邁阿密、芝加哥三座城市，為 Uber Eats、Grubhub、DoorDash 送餐點與雜貨，模型就用這支車隊的真實路況經驗訓練。早期鋪開成果：遠端監控人員介入減少約三分之一，擁擠環境裡機器人速度提升逾 50%。原始資料見 [GlobeNewswire 官方新聞稿](https://www.tradingview.com/news/globenewswire:d96226a74094b:0-serve-robotics-launches-shared-space-foundation-model-bringing-end-to-end-autonomy-to-sidewalks/) 與 [Reuters 報導](https://www.reuters.com/technology/serve-robotics-launches-ai-model-faster-robots-fewer-human-interventions-2026-12-02/)。

## 為什麼重要

第一，這是已經在跑的車隊換腦，不是試點簡報：Physical AI 的落地成效，第一次以介入率這種營運指標呈現，而介入率就是人力成本的代理指標。第二，舊方法的天花板很清楚：手寫規則加遠端人力兜底，規模化等於人力線性成長；端到端模型讓整支車隊共享同一套經驗，一台學到的判斷全車隊一起變好。第三，限制照實講：介入少三分之一與速度快逾五成都是 Serve 自報、未經第三方核實，而且是鋪開初期的成果，不是全車隊長期數字；介入率的絕對值、每單成本變化與事故率都沒有公布；芝加哥試點在 2027 年 5 月後，還要市議會核准才能續跑。

## 接下來看什麼

全車隊鋪開後的長期介入率與事故數據；每單成本是否真的下降；芝加哥試點的續跑核准結果；以及其他外送與物流業者是否跟進端到端導航模型。

## 延伸閱讀

- [大型語言模型 (LLM) 深度頁](https://deep-learning-101.github.io/Large-Language-Model)：本站的 AI Agent 與企業落地案例整理，本案的完整條目 (落地範圍、成效口徑與痛點分析) 之後也會收進這裡。

## 更新紀錄

- 2026-12-03：首次發布。
