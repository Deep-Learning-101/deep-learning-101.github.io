---
layout: default
title: "Nano Banana 3：改一個杯子，全圖只動 1.2% 像素"
description: "Google 新一代圖像模型 Nano Banana 3 把 AI 生圖從反覆抽卡推向工業級非破壞性編輯：物件級編輯、自動拆圖層、可編輯 SVG、最高 8K 超解析度。實測改杯子顏色全圖僅 1.2% 像素變動，紅筆標註 8 處修改一句提示詞全部命中；但拆圖層會遺漏陰影，純生成寫實度 Pro 版仍更勝一籌。"
permalink: /News/2026-12-10-nano-banana-3
date: 2026-12-10
lang: zh-Hant
image: /images/nano-banana-3-news.png
keywords: ["Nano Banana 3", "Gemini", "AI 生圖", "圖像編輯", "SVG", "SynthID"]
tags: ["AI快訊", "電腦視覺"]
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-10 (台北時間)
**事件時間**：2026-12-08 (Google 官方部落格發布)

# Nano Banana 3：改一個杯子，全圖只動 1.2% 像素

改一個杯子的顏色，全圖只有 1.2% 的像素變動，其中 99.8% 集中在杯子本身。Google 新一代圖像模型 Nano Banana 3 的賣點不在畫質更好，而在它終於敢承諾一件事：只改你要改的地方，剩下 99% 原封不動。這一步，讓 AI 生圖從反覆抽卡的像素盲盒，正式跨進工業級非破壞性編輯。

![Nano Banana 3：1.2% 像素變動](/images/nano-banana-3-news.png)

## 發生什麼事

Nano Banana 3 把 Photoshop 的邏輯裝進模型：物件級編輯可指定 HEX 色值改色，自動拆圖層並補全遮擋背景，輸出透明背景與分層可編輯 SVG，最高支援 8K 超解析度，圖中文字還能翻譯本地化。它已接入 Adobe、Figma Weave、Comfy 與 Unreal Engine 等專業生態。

第三方實測給出正反兩面證據。正向：咖啡館改杯子顏色，全圖僅 1.2% 像素變動；測試者 Ramanpal Singh 在客廳照上用紅筆標註 8 處修改，一句提示詞全部命中。邊界：圖層拆分時會遺漏桌面陰影，重疊後立體感減弱；在 The Decoder 的橫向評測中，單論純生成的自然與寫實度，Nano Banana Pro 仍勝過 Nano Banana 3。

戰略層面，Google 延攬前蘋果 iPhone 相機介面設計師 Johnnie Manzari 重構 Gemini 創作介面，把 AI 圖像創作從提示詞驅動推向視覺交互驅動。所有輸出強制嵌入 SynthID 浮水印與 C2PA 憑證。

![Nano Banana 3 資訊圖](/images/nano-banana-3.png)

## 為什麼重要

當生圖畫質已達高標，決定 AI 能否進入商業設計工作流的關鍵，不再是擬真度，而是可控性：能不能只改 1% 而不毀掉剩下 99%，以及能否輸出透明背景與分層 SVG 供下游軟體接手。多模態視覺標註取代冗長 Prompt，直接在圖片上畫紅筆寫字就能精準執行修改，「不會寫提示詞」不再是創作障礙。

對 Photoshop 是威脅還是共生，答案偏向後者：Nano Banana 3 正主動接入 Adobe 與 Figma，Google 的策略更像是成為底層引擎，而非直接取代專業軟體；尤其在陰影歸屬、精細排版與極致寫實生成上，AI 仍需與傳統工具互補。

## 接下來看什麼

實務上，團隊或許得採取混合流程：Pro 生成底圖，再用 3 代精修。值得觀察的是高度可控的結構化模型與追求美學極致的生成模型之間是否存在技術取捨，以及 Gemini 新介面在視覺交互驅動下，能否真的把專業設計力交到一般人手上。版權與溯源也已成為標配：強制浮水印與憑證有助企業合規，但商業設計流程中的 AI 參與度將變得完全透明。

## 延伸閱讀

- [Google 官方部落格：Nano Banana 3](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)
- [VentureBeat 報導](https://venturebeat.com/technology/googles-nano-banana-3-is-here-and-now-lets-you-spot-edit-ai-images-upscale-to-8k-and-export-svgs-via-api)
- [Wired 報導：Google 與前蘋果設計師](https://www.wired.com/story/google-wants-ai-art-to-grow-up-and-hired-an-ex-apple-designer-to-lead-the-effort/)
- [AI Agent 深度整理](https://deep-learning-101.github.io/AI-Agent)

## 更新紀錄

- 2026-12-10：首次發布。
