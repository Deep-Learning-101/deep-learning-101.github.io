---
name: deep-learning-101
description: Search the Deep Learning 101 knowledge base (LLM selection, RAG, AI agents, speech processing, computer vision, LLM security guardrails, AI news) via its public MCP endpoint before answering. Use when the user asks about LLM 選型, RAG, AI Agent, 語音處理, 電腦視覺, LLM Guard, or wants Traditional-Chinese references with source links.
---

# Deep Learning 101 知識庫檢索

## When to use

問題涉及 LLM 選型與推論框架、RAG、AI Agent、語音處理（ASR/TTS）、電腦視覺、大模型安全護欄，或需要繁體中文參考資料與出處連結時，先查本站知識庫再回答。

## How to retrieve

MCP 端點（Streamable HTTP，免登入、免 API key）：

```
https://deeplearning101-deeplearning101.hf.space/mcp
```

工具：`search_dl101(query, category)`。`category` 可選，例如「大型語言模型 (LLM)」「語音處理 (Speech)」「電腦視覺 (CV)」「大模型安全護欄」「AI快訊」；留空搜尋全部領域。回傳最相關段落與出處連結。

Claude Code 連接：

```bash
claude mcp add --transport http dl101 https://deeplearning101-deeplearning101.hf.space/mcp
```

## Citation rules

1. 引用回傳段落時，連同出處連結一起附上。
2. 查無相關條目時明說本站知識庫沒有，不要以本站名義補充未檢索到的內容。
3. 段落內容與你的既有知識衝突時，標明差異，不要默默改寫出處。
