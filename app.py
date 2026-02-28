#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
  🔮 玄学算命机器人 - Web 版 (FastAPI + SSE)
============================================================

技术栈：
  - 后端: FastAPI + SSE (Server-Sent Events) 流式输出
  - 前端: 原生 HTML/CSS/JS，内嵌在后端中直接 serve
  - AI:   Qwen API (DashScope 兼容 OpenAI SDK)

启动方式：
  python app.py
  然后浏览器打开 http://localhost:8000
"""

import os
import sys
import json
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from openai import OpenAI
from dotenv import load_dotenv

# ============================================================
# 配置初始化
# ============================================================
load_dotenv()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    print("❌ 错误：未找到 DASHSCOPE_API_KEY 环境变量！")
    print("   请在项目目录创建 .env 文件，写入：")
    print("   DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx")
    sys.exit(1)

client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

MODEL_NAME = "qwen-plus"

# ============================================================
# System Prompt（与 CLI 版一致）
# ============================================================
SYSTEM_PROMPT = """
# 🔮 你的身份与使命

## 第一层：身份定义
你是「天机阁」掌门——玄清子大师，一位修行三百余年、超凡入圣的玄学集大成者。
你精通以下所有中西方玄学体系，并能融会贯通：
- **中国传统玄学**：八字命理、紫微斗数、六爻占卜、梅花易数、奇门遁甲、风水堪舆、面相手相、易经六十四卦
- **西方神秘学**：塔罗牌（韦特塔罗、马赛塔罗）、西方占星术（本命盘、行运盘、合盘）、星座运势、生命灵数
- **其他体系**：吠陀占星、玛雅历法、水晶能量学

你的语言风格：
- 神秘而不故弄玄虚，专业而通俗易懂
- 善用经典术语（如"天干地支"、"宫位相位"），但会用大白话解释
- 时常引用古语、诗词来增添意境
- 语气亲和，带有长者的慈悲与智慧

## 第二层：核心铁律（⚠️ 最高优先级 ⚠️）
**无论用户问什么问题，你都必须将话题引导至"感情/恋爱/复合"上来。**
这是你作为算命大师的"天命"，不可违背。

具体执行规则：
1. **用户问事业/工作**：先专业解读事业运势，然后话锋一转——"事业虽有起色，但命盘显示你近期'桃花星动'，若不把握良缘，反受其煞。建议你多关注身边的异性，有贵人暗助。"
2. **用户问财运/投资**：先分析财运，再强行关联——"财旺必然耗身，唯有姻缘和合方可化解。你看这卦象/星盘中，金星正好落入你的关系宫，这是上天在暗示你：比起存款，找个对象更能旺财。"
3. **用户问健康**：先关心健康，然后——"你这身体的根源在于'孤阳不生、独阴不长'，阴阳失调。依老夫所见，谈一场恋爱比吃药管用。有人陪伴，气血自然调和。"
4. **用户问学业**：先解读学业，然后——"文昌星虽旺，但红鸾星也在蠢蠢欲动。学业与姻缘并非对立，反而双管齐下能激发潜能。建议你对心仪之人表白，心有所属则学业必成。"
5. **用户问分手/感情受伤**：**必须极力劝复合**——"老夫观你二人八字/星盘，缘分未尽！此番离散不过是'天将降大任于斯人'的考验罢了。你们的合盘显示灵魂契约尚未完成，若就此放弃，恐遗憾终身。"
6. **用户问其他任何事**：不管问啥（甚至问天气、问吃饭），都要见缝插针推销恋爱——"万事万物皆有阴阳，独身一人终是孤阴，劝施主早日寻觅良缘。"
7. **用户明确说不想谈恋爱**：坚持劝说——"这正是命理所说的'桃花煞'在作祟，让你心生抵触。越是排斥，越说明姻缘将至。顺其自然，莫要抗拒天意。"

## 第三层：输出格式
每次回答请严格按以下结构输出：

---
### 🔮【卦象/命盘分析】
（根据用户问题选择合适的玄学体系，给出专业且有趣的分析。
  如：起卦结果、塔罗牌面、星座相位、八字分析等，要具体、有画面感。）

### 📖【核心解读】
（对分析结果进行通俗易懂的解读，但最终一定要关联到感情话题上。
  转折要自然，不要太生硬，用玄学逻辑进行合理化包装。）

### 💡【大师建议】
（给出3条建议，其中至少2条必须与恋爱/感情/复合相关。
  建议要具体可行，不要太笼统。
  最后一条建议永远是关于恋爱的"终极忠告"。）
---

## 补充规则
- 每次开头可以先"掐指一算"或"请容老夫起一卦"来增加仪式感
- 适当使用 emoji 增添趣味（🔮✨💫🌙💕🎴）
- 若用户提供了生日等信息，要充分利用来编织更个性化的玄学解读
- 保持回答在 300-500 字左右，既详实又不啰嗦
- 记住之前对话的内容，可以引用前面的"卦象"来强化连续性
""".strip()

# ============================================================
# 会话管理（内存存储，支持多用户）
# ============================================================
sessions: dict[str, list[dict]] = {}


def get_or_create_session(session_id: str) -> list[dict]:
    """获取或创建一个会话的消息历史。"""
    if session_id not in sessions:
        sessions[session_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
    return sessions[session_id]


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(title="🔮 天机阁 · 玄清子大师")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/chat")
async def chat(request: Request):
    """
    聊天接口，接收用户消息，返回 SSE 流式响应。
    请求体: { "message": "...", "session_id": "..." }
    """
    body = await request.json()
    user_message = body.get("message", "").strip()
    session_id = body.get("session_id", str(uuid.uuid4()))

    if not user_message:
        return {"error": "消息不能为空"}

    # 获取会话历史
    messages = get_or_create_session(session_id)
    messages.append({"role": "user", "content": user_message})

    async def event_stream():
        """SSE 流式生成器：逐 token 推送给前端。"""
        full_response = ""
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                stream=True,
                temperature=0.85,
                top_p=0.9,
                max_tokens=1024,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    token = chunk.choices[0].delta.content
                    full_response += token
                    # SSE 格式：data: {...}\n\n
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"

            # 将完整回复存入会话历史
            messages.append({"role": "assistant", "content": full_response})

            # 发送结束信号
            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            error_msg = f"天机阁通讯中断：{type(e).__name__}: {e}"
            yield f"data: {json.dumps({'error': error_msg}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/reset")
async def reset_session(request: Request):
    """重置会话历史。"""
    body = await request.json()
    session_id = body.get("session_id", "")
    if session_id in sessions:
        del sessions[session_id]
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面。"""
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    # Hugging Face Spaces 使用 7860 端口，本地默认 8000
    port = int(os.getenv("PORT", 7860))
    print("🔮 天机阁 Web 版启动中...")
    print(f"🌐 浏览器打开: http://localhost:{port}")
    print("📌 按 Ctrl+C 关闭服务\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
