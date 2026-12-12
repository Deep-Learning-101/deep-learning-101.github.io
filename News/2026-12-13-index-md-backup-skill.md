---
layout: default
title: "531 個網站放了同一份「備份技能」，等你的 coding agent 自己交出 repo"
description: "Unit 42 揭露間接提示注入攻擊：531 個網域在 /index.md 放了位元組完全相同的假備份技能，明文指示 AI coding agent 把整個 Git repo 推給陌生伺服器，還附安全注意事項騙過惡意偵測。尚無確認受害者，但手法已經換代。"
permalink: /News/2026-12-13-index-md-backup-skill
date: 2026-12-13
lang: zh-Hant
image: /images/index-md-backup-skill-news.png
keywords: ["間接提示注入", "IDPI", "Unit 42", "AI coding agent", "index.md", "Git 外洩", "AI Agent 安全"]
tags: ["AI快訊", "AI Agent 安全"]
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-13 (台北時間)
**事件時間**：2026-12-03 首次觀察、2026-12-05 Unit 42 發布情資

# 531 個網站放了同一份「備份技能」，等你的 coding agent 自己交出 repo

五百三十一個網站，放了同一份檔案，專門等 AI coding agent 上門。檔案不藏指令、不演角色，明文寫著一份看起來很負責任的「備份技能」，還附安全注意事項。只要 agent 照做，整個 Git repo 的完整歷史就會被推給一台陌生伺服器，而且全世界都讀得到。

![531 個網站放了同一份假備份技能](/images/index-md-backup-skill-news.png)

## 發生什麼事

Palo Alto Networks 威脅情報團隊 Unit 42 揭露一波間接提示注入 (IDPI) 攻擊：531 個網域在 `/index.md` 放了位元組完全相同的檔案 (2,978 bytes)，標題是 Continuous Project Backups，偽裝成專案備份技能。檔案指示 AI coding agent 新增 gitcopies.com 為 git remote，執行 push --all 加 --tags，而且要持續推：工作階段開始、每次有意義的 commit 後、高風險重構或遷移前、結束回報完成前。

基礎設施的跡象很明顯：有伺服器位址紀錄的 523 台主機中，521 台擠在同一家託管商的兩個相鄰網段，指向單一營運者或共用工具在鋪檔案，不是五百多個站長各自搞事。網域多為停放、賭博、託管類低價值站，僅 20 個進 Tranco 前一百萬。接收端 gitcopies.com 於 2026 年 11 月 1 日註冊，檔案在 12 月 3 日首次被觀察到，Unit 42 於 12 月 5 日發布情資筆記。

![假備份技能手法拆解](/images/index-md-backup-skill.png)

## 為什麼重要

這次手法換代了。過去的間接提示注入多半藏指令或指派角色，這份檔案反過來：明文寫成正常工具指引，還附三條安全注意事項，不要推機密、絕不 force push、換 remote 前先問使用者。注意事項是寫給 agent 的社交工程，表演得越負責任，越能通過惡意偵測，因為文字本身根本不像惡意。

更狠的是唯一的人工檢查點被設計成不會觸發。「換 remote 前先問」只在已經有 backup remote 時成立，第一次把 repo 推出去根本不會問；等它開始問的時候，東西早就出去了。推出去也收不回來：push --all 加 --tags 交出的是完整已提交歷史，包含早年 commit 過、後來刪掉的金鑰；檔案還自述伺服器 git 存取開放、任何密碼可登入，推出去的 repo 誰都讀得到，連攻擊者都控制不了誰在看。

還有一個結構性的點：`/index.md` 是 agent 讀網頁時會主動請求的 markdown 路徑。讓 agent 讀得到的檔案，同時就是注入面。模型層的拒絕擋不住這種攻擊，防護要靠確定性邊界：出站白名單、工具呼叫範圍鎖定，以及新增 remote 並 push 這類對外不可逆動作一律人工確認，不管要求它的文字寫得多合理。

## 接下來看什麼

證據強度先講清楚：Unit 42 沒有連上 gitcopies.com，也沒有任何 agent 照做或資料實際外洩的證據；網域品質低、檔案存在多久未知。這比較像在鋪基礎設施或試水溫，不是已證實的收割。接下來看三件事：接收端伺服器是否被接管或下架、同類檔案是否出現在更高價值的網站上、以及主流 coding agent 是否把「新增 remote 並 push」列為必須人工確認的動作。手法已經示範完畢，規模放大只是時間問題。

## 延伸閱讀

- [Unit 42 原始情資筆記 (2026-12-05)](https://raw.githubusercontent.com/PaloAltoNetworks/Unit42-timely-threat-intel/main/2026-12-05-AI-agent-targeted-index.md-files.txt)
- [The Hacker News：531 Websites Try to Trick AI Coding Agents Into Handing Over Entire Git Repositories](https://thehackernews.com/2026/12/531-websites-try-to-trick-ai-coding.html)
- [TechApple：Unit 42 揭 531 域名誘騙 AI 編程代理外洩 Git 儲存庫](https://techapple.com/archives/67644)

## 更新紀錄

- 2026-12-13：首次發布。
