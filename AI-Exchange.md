---
layout: default
title: "AI 技術討論交流：演講邀約、技術交流與社群合作"
title_seo: "AI 技術討論交流 | Deep Learning 101"
description: "Deep Learning 101 發起人 TonTon Huang 的技術交流頁：技術演講與分享邀約、AI 與資安主題交流、社群與活動合作，聯絡方式都在這裡。"
permalink: /AI-Exchange
lang: zh-Hant
---

{% include header.html %}

---

{% include ai-share.html %}

---

# AI 技術討論交流

Deep Learning 101 不只是知識庫，也是一個持續交流的技術社群。這一頁是對外的交流窗口：技術演講與分享邀約、主題討論、社群與活動合作，都可以從這裡開始。

## 可以交流的主題

- 生成式 AI 與大型語言模型：選型、落地與評測，本站的 [LLM 知識庫](https://deep-learning-101.github.io/Large-Language-Model) 就是長期整理的成果。
- AI Agent 與安全護欄：Agent 工具呼叫管控、提示詞注入防禦，延伸閱讀 [AI 大模型安全護欄綜合報告](https://deep-learning-101.github.io/cyber/LLM-Guard)。
- AI 安全攻防：紅隊視角的攻擊手法與防禦對策，延伸閱讀 [LLM 安全攻防策略深度解析](https://deep-learning-101.github.io/cyber/LLM-Offense)。
- 企業 AI 落地經驗：從試點到上線的實務問題，本站 [AI 事件快訊](https://deep-learning-101.github.io/News) 持續追蹤產業案例。

## 交流形式

- 技術演講與內部分享邀約：企業、學校與社群活動都可以談。
- Meetup 主題交流：想在 Deep Learning 101 社群分享或聽特定主題，先到 [議題平台](https://1999.twman.org) 提交或訂閱議題。
- 線上交流會議：一對一或小範圍的技術主題討論。
- 社群與內容合作：共同企劃、專題共創與活動合辦。

## 📅 線上預約

歡迎提交你想在 Deep Learning 101 社群交流分享的議題，或訂閱候選議題，排程確定後會自動收到通知。

<iframe src="https://1999.twman.org/embed" width="100%" height="640" frameborder="0" style="border-radius:12px;border:1px solid #e5e7eb;"></iframe>

[➕ 提交新議題](https://1999.twman.org/submit) &nbsp;&nbsp; [📋 查看完整平台](https://1999.twman.org)

<script>
// 接收 embed iframe 的互動事件，轉送到本頁 GA4
window.addEventListener('message', function(e) {
  if (e.origin !== 'https://1999.twman.org') return;
  var d = e.data;
  if (!d || d.type !== 'dl101_ga') return;
  if (typeof gtag !== 'function') return;
  gtag('event', d.event, {
    event_category: 'embed_widget',
    topic_title:    d.title  || undefined,
    page_location:  window.location.pathname,
  });
});
</script>

## 關於發起人

TonTon Huang Ph.D.，Deep Learning 101 社群發起人。社群 2016 年成立，從台北 101 的實體聚會開始，現在以線上知識庫與社群持續運作，Facebook 社團約 1.7 萬名成員。曾任 HITCON 2015 Keynote 講者，長期研究 AI 與資訊安全，並經營本站的知識庫整理。個人完整經歷見 [個人網站](https://www.twman.org/)。

## 聯絡方式

- LinkedIn：[TonTon Huang](https://www.linkedin.com/in/tontonhuang/)
- Facebook 社團：[台灣人工智慧社團](https://www.facebook.com/groups/525579498272187/)
- Meetup 議題：[提交或訂閱議題](https://1999.twman.org)

演講與交流邀約請先透過 LinkedIn 訊息說明主題、形式與時間，比較容易接上。
