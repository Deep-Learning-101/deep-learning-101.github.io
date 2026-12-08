---
layout: default
title: "Kandinsky Lab 開源 ImageSR 2.0：單一步驟放大 2 倍或 4 倍，一組權重、MIT 授權"
description: "Kandinsky Lab 開源圖像超解析模型 Kandinsky ImageSR 2.0，約 4.5B 參數，單一步驟完成 2 倍或 4 倍放大，同一組權重服務兩種倍率，變換器與管線採 MIT 授權。官方 H100 計時：1K 圖放大 4 倍約 8 秒。本篇整理已查證的規格、計時與限制。"
permalink: /News/2026-12-02-kandinsky-imagesr-2-0
date: 2026-12-02
lang: zh-Hant
keywords: ["Kandinsky ImageSR 2.0", "Kandinsky Lab", "超解析", "圖像增強", "開源模型"]
tags: ["AI快訊", "CV"]
image: /images/2026-12-02-kandinsky-imagesr-2-0.jpg
---

{% include header.html %}

---

{% include ai-share.html %}

---

**整理**：Deep Learning 101 (AI 協作整理)
**編修**：[TonTon Huang Ph.D.](https://twman.org)
**首次發布**：2026-12-02 (台北時間)
**事件時間**：2026-11-24，模型開源上架 Hugging Face

# Kandinsky Lab 開源 ImageSR 2.0：單一步驟放大 2 倍或 4 倍，一組權重、MIT 授權

把舊照片與低解析素材放大，選擇一直不多：付費服務按張計費、圖片還得上傳出門，開源模型則多半要多步擴散慢慢等。Kandinsky Lab 的 ImageSR 2.0 走一步擴散：圖片進去，一步就放大完成，而且 2 倍與 4 倍共用同一組權重，不用寫提示詞。

## 發生什麼事

Kandinsky Lab 推出圖像超解析模型 Kandinsky ImageSR 2.0，約 4.5B 參數，建立在 Kandinsky 5 變換器上，以 Diffusers 套件發布，變換器與管線採 MIT 授權。關鍵設計是一組權重、兩種倍率：同一套變換器權重同時服務 2 倍與 4 倍放大，不必各存一份檢查點；它拿掉文字編碼器，改把零文字條件預先烘進權重，輸入只有圖片；另有創造力刻度 0 至 8 可調 (預設 4)，控制補細節的程度，還有 1 倍原尺寸增強模式，可以只清理圖片不放大。官方在 H100 上的計時：1K 圖放大 2 倍約 2.9 秒、放大 4 倍約 8.0 秒，2K 放大 2 倍約 7.8 秒；分塊處理最高可輸出 8K (8192×8192)，編譯後 4 倍放大峰值只需約 9.4GB 顯示記憶體。Hugging Face 有免費試玩空間，ComfyUI 節點與 GGUF 量化版也齊全。原始資料見 [HF 模型卡](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)。

## 為什麼重要

第一，MIT 授權加上一步生成，讓超解析從「按張買的服務」變成「能嵌進自家後端的元件」：歷史照片批次修復、行銷與印刷素材從 1K、2K 放大到 4K、8K、內容平台按需生成高解析縮圖，都用得上。第二，一組權重服務兩種倍率，省的是部署與維護成本，不必為不同倍率各養一份模型。第三，限制照實講：官方只公布計時數字，沒有公開畫質對照基準，放大品質與其他超解析模型的勝負尚未驗證，所有計時皆官方公布、尚未獨立複現；隨附的 VAE 來自 Black Forest Labs 的 FLUX.1-schnell、採 Apache 2.0，與變換器的 MIT 不同，商用前要分開確認；本地部署以 NVIDIA GPU 為主，走 PyTorch 加 CUDA，不是隨裝即用。

## 接下來看什麼

第三方畫質對照評測出現後，它的實際排名；GGUF 量化版在消費級顯卡上的速度與畫質取捨；以及 ComfyUI 生態的採用速度。

## 延伸閱讀

- [電腦視覺 (Computer Vision) 深度頁](https://deep-learning-101.github.io/Computer-Vision)：本站的文生圖與視覺模型整理，本案的完整條目 (計時全表與架構細節) 收錄於此頁。

## 更新紀錄

- 2026-12-02：首次發布。
