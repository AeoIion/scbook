# -*- coding: utf-8 -*-
"""意图路由：判断用户问题属于"概念理论"还是"案例应用"。"""
from loguru import logger

from ..utils.llm import llm_call

_ROUTER_PROMPT = """\
用户向《商业地产决策理论与战略实践》（王玮著）一书的智能问答助手发来如下消息：
"{message}"

请判断用户的提问属于哪个模块：
- concept（概念理论）：询问书中的概念定义、核心理论、人物/年代/术语、公式推导本身、章节内容介绍
  例：什么是中心地理论？谁提出了最小差异化？资本化率公式是什么？商业地产和住宅地产有什么区别？
- case（案例应用）：询问具体案例分析、计算题、对比诊断、实战推演、把书中知识应用到现实情境
  例：6万人商圈能建多大购物中心？西田悉尼是怎么把估值从7亿做到56亿的？分析一下苏宁云店为什么失败？
- unknown：问候、闲聊、关于对话本身的问题（如"我刚才问了什么"），以及无法明确归入以上两类

只输出以下之一（不要任何解释）：
concept
case
unknown"""


async def detect_module(message: str) -> str:
    """根据用户消息自动判断模块，返回 "concept" | "case" | "unknown"。"""
    try:
        # max_tokens=200：DeepSeek 是 reasoning model，会先在 reasoning_content
        # 烧若干 tokens，再在 content 输出最终标签。设小了会导致 content 为空。
        resp = (await llm_call(
            messages=[{"role": "user", "content": _ROUTER_PROMPT.format(message=message)}],
            temperature=0.0,
            max_tokens=200,
        )).strip().lower()

        if resp.startswith("concept"):
            return "concept"
        elif resp.startswith("case"):
            return "case"
        else:
            return "unknown"
    except Exception as e:
        logger.warning(f"意图识别失败: {e}")
        return "unknown"
