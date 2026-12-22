---
title: Deep Learning 101 MCP 伺服器：讓你的 AI 工具直接查本站知識庫
description: Deep Learning 101 提供免費 MCP 端點，Claude、ChatGPT、Cursor 等 AI 工具貼上網址即可檢索本站 LLM、RAG、語音、電腦視覺與大模型安全知識庫，回傳段落與出處連結，查無明說不編造。
permalink: /MCP
---

# Deep Learning 101 MCP 伺服器

本站知識庫開放 MCP（Model Context Protocol）端點，讓你的 AI 工具直接檢索本站內容並附出處引用，不用自己開網頁找。

- **端點**（Streamable HTTP）：`https://deeplearning101-deeplearning101.hf.space/mcp`
- **費用**：免費，免登入、免 API key
- **工具**：`search_dl101(query, category)`，檢索大型語言模型（LLM）、自然語言處理（NLP）、語音處理、電腦視覺、大模型安全與 AI 快訊，回傳最相關段落與出處連結；查無相關條目時明說，不編造。

## 連接方式

Claude Code：

```bash
claude mcp add --transport http dl101 https://deeplearning101-deeplearning101.hf.space/mcp
```

Codex CLI：

```bash
codex mcp add dl101 --url https://deeplearning101-deeplearning101.hf.space/mcp
```

Claude（網頁／桌面）、ChatGPT、Cursor、Gemini CLI：在連接器（Connectors）或 MCP 設定中新增自訂伺服器，貼上端點網址即可。

## 引用規則

回傳段落請連同出處連結一起引用；查無結果代表本站知識庫沒有相關條目，請勿以本站名義補充未檢索到的內容。

## 網頁版助手

不想接 MCP 的話，也可以直接用網頁版問答：[Deep Learning 101 小助手](https://huggingface.co/spaces/DeepLearning101/DeepLearning101)。
