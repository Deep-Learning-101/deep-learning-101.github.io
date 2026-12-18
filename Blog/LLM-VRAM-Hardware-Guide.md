---
layout: default
title: "本地 LLM 硬體需求估算：VRAM 怎麼算？7B 到 70B 顯卡與 Mac 對照"
description: "本地跑 LLM 需要多少 VRAM？用參數量乘量化位元數估算權重大小，再加 KV cache 與上下文長度，附 7B、14B、32B、70B 對照表與消費級顯卡、Mac 統一記憶體選購建議。"
permalink: /Blog/LLM-VRAM-Hardware-Guide
lang: zh-Hant
keywords: ["LLM VRAM 估算", "本地 LLM 硬體需求", "顯卡跑 LLM", "量化 INT4", "KV cache", "Ollama 硬體"]
tags: ["推論框架", "LLM 部署", "硬體估算", "實戰指南"]
---


{% include header.html %}

---

{% include ai-share.html %}

---

**作者**：[TonTon Huang Ph.D.](https://twman.org)
**最後查證更新**：2026-12-17（顯卡規格以製造商公開規格為準，價格波動大，本文不列售價）

> 📌 **技術速覽**
**本地跑 LLM，顯卡 VRAM 要買多大？**
> 先算權重：參數量（B）× 每參數位元組數。FP16 每參數 2 bytes、INT8 約 1 byte、INT4 約 0.5 byte。所以 7B 模型 INT4 約 3.5GB、14B 約 7GB、32B 約 16GB、70B 約 35GB。再加上 KV cache（隨上下文長度與同時請求數成長）與框架額外開銷，實務上預留權重的 1.2 到 1.5 倍。16GB 顯卡可跑 14B INT4 並留長上下文空間；24GB 可跑 32B INT4；70B INT4 需要 40GB 以上等級，消費級單卡放不下，要靠 Mac 大容量統一記憶體、多卡或 CPU 分流。

---

# 本地 LLM 硬體需求估算：VRAM 怎麼算

選框架之前先算硬體。框架比較見 [vLLM、Ollama、SGLang、LLaMA.cpp 推論框架對決](/Blog/vLLM-Ollama-SGLang-LLaMAcpp)，模型選型見 [LLM 大型語言模型總頁](/Large-Language-Model)。本文只回答一個問題：想跑的模型，需要多少記憶體。

## 一、權重大小：參數量 × 量化位元數

模型權重佔用的記憶體可以用一條公式估算：

**權重 GB ≈ 參數量（B）× 每參數位元組數**

| 精度 | 每參數位元組 | 說明 |
|---|---|---|
| FP16／BF16 | 2 bytes | 原始精度，不量化 |
| INT8／Q8 | 約 1 byte | 品質損失通常很小 |
| INT4／Q4 | 約 0.5 byte | 本地部署最常用，GGUF 的 Q4_K_M 約 0.55 到 0.6 byte |

套到常見模型尺寸（以下皆為公式估算，實際檔案大小因量化格式與詞彙表大小略有差異）：

| 模型尺寸 | FP16 | INT8／Q8 | INT4／Q4 |
|---|---|---|---|
| 7B | 約 14GB | 約 7GB | 約 3.5GB |
| 14B | 約 28GB | 約 14GB | 約 7GB |
| 32B | 約 64GB | 約 32GB | 約 16GB |
| 70B | 約 140GB | 約 70GB | 約 35GB |

注意 MoE（混合專家）模型：總參數量決定權重大小，每 token 啟用的參數量決定速度。例如總量 35B、啟用 3B 的 MoE，權重仍要放下完整的 35B，不能用 3B 估算記憶體。

## 二、KV cache：上下文越長、同時請求越多，吃越多

生成時每個 token 的 Key 與 Value 向量要留著，這就是 KV cache（鍵值快取）。大小公式：

**每 token KV cache = 2 × 層數 × KV head 數 × head 維度 × 每元素位元組數**

以 Llama 3 系列為例（FP16 KV cache）：

- 8B（32 層、8 個 KV head、head 維度 128）：每 token 約 128KB。8K 上下文約 1GB，32K 約 4GB，單一請求。
- 70B（80 層、8 個 KV head、head 維度 128）：每 token 約 320KB。8K 上下文約 2.6GB，32K 約 10GB，單一請求。

三個放大因素：上下文長度線性放大；同時服務的請求數（batch）線性放大；部分框架支援 KV cache 量化（INT8／FP8）可再砍半。個人單人使用、8K 上下文時 KV cache 通常不是瓶頸；做 API 服務或長文件 RAG 時，它會變成主要成本，這也是 vLLM 的 PagedAttention 與 SGLang 的 RadixAttention 在解決的問題。

## 三、總需求估算步驟

1. 用公式算權重大小。
2. 估 KV cache：每 token 大小 × 預計上下文長度 × 同時請求數。
3. 兩者相加後乘 1.1 到 1.2，預留框架與 CUDA context 等額外開銷；抓不準就用權重的 1.2 到 1.5 倍當總需求。

範例：32B 模型 INT4、32K 上下文、單人使用。權重約 16GB，KV cache 依架構約 2 到 4GB，總需求約 20 到 24GB。結論：24GB 顯卡勉强可跑但上下文要節制，32GB 才寬裕。

## 四、消費級顯卡對照（2026-12 查證規格）

| 顯卡 | VRAM | 適合的模型（INT4） |
|---|---|---|
| RTX 4060 Ti 16GB／RTX 5060 Ti 16GB | 16GB | 14B 舒適，32B 放不下完整權重 |
| RTX 3090／RTX 4090 | 24GB | 32B 可跑，上下文與 batch 受限 |
| RTX 5090 | 32GB | 32B 舒適含長上下文，70B INT4 仍放不下 |

速度不只看容量：記憶體頻寬決定生成速度上限。RTX 5090 頻寬 1,792 GB/s、RTX 4090 為 1,008 GB/s、RTX 4060 Ti 為 288 GB/s（製造商公開規格）。同樣放得下，頻寬差 3 倍，生成速度就差一個等級。本文不列跑分數字，實際速度依框架、量化格式與上下文而定。

## 五、Mac 統一記憶體怎麼估

Apple Silicon 的統一記憶體（Unified Memory）由 CPU 與 GPU 共用，模型權重與 KV cache 都從這裡出，但作業系統與其他程式也要用。實務估算：可用量約為總記憶體的 70% 到 75%（系統預設的 GPU 記憶體上限約在此範圍，可調整但不建議吃滿）。

- 16GB Mac：可用約 11 到 12GB，跑 14B INT4（約 7GB）加中等上下文可以，32B 不行。
- 32GB Mac：可用約 22 到 24GB，32B INT4 可跑。
- 64GB 以上 Mac：70B INT4（約 35GB）加 KV cache 放得下，這是消費級單卡做不到、Mac 的主要優勢；代價是記憶體頻寬通常低於高階獨顯，生成速度較慢。

## 六、選購建議

- **先決定模型，再買硬體**：用上面公式算出總需求，買大一級，不要買剛好。
- **個人開發與學習**：16GB 顯卡或 32GB Mac，14B INT4 已能涵蓋多數中文任務；框架選 Ollama 或 LLaMA.cpp。
- **認真本地部署 32B**：24GB 是下限、32GB 是舒適線；要服務多人或長上下文，優先考慮頻寬與 KV cache 管理（vLLM／SGLang）。
- **想跑 70B**：消費級單卡無解。選項是 64GB 以上 Mac、多卡（注意 PCIe 通道與框架支援）、或 CPU＋GPU 分流（llama.cpp 可把部分層放 CPU，速度明顯下降）。
- **不要只看 VRAM 數字買卡**：同容量下頻寬差異直接決定速度；二手卡注意散熱與保固。

## 延伸閱讀

- [本地 LLM 推論框架對決：vLLM vs Ollama vs SGLang vs LLaMA.cpp](/Blog/vLLM-Ollama-SGLang-LLaMAcpp)
- [LLM 大型語言模型總頁：模型發布追蹤與選型](/Large-Language-Model)
- [RAG 實戰：Chunking、混合檢索與 Reranker](/RAG)

## 更新紀錄

- 2026-12-17：首次發布。公式與對照表為估算，顯卡規格查證日期同日。
