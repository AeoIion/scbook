# -*- coding: utf-8 -*-
"""LLM 调用封装。"""
import json
from typing import AsyncIterator, Dict, List, Optional

import httpx
from loguru import logger

from ..config import Config, _strip_think_blocks


def _build_payload(
    messages: List[dict],
    temperature: float,
    max_tokens: int,
    stream: bool,
    extra_body: Optional[Dict] = None,
) -> Dict:
    payload: Dict = {
        "model": Config.LLM_MODEL_ID,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if Config.LLM_API_KEY:
        # 外部 API（DeepSeek-v4-flash）：实测 `thinking: {type: disabled}` 能真正关闭
        # 推理 token 消耗，避免低 max_tokens 时 content 被推理预算挤空。
        # 其他写法（enable_thinking/reasoning=false/reasoning_effort=minimal）DeepSeek
        # 接受但不生效。
        payload["thinking"] = {"type": "disabled"}
    else:
        # 本地 vLLM：用此字段关闭 <think> token
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if extra_body:
        payload.update(extra_body)
    return payload


def _build_headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if Config.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {Config.LLM_API_KEY}"
    return headers


async def llm_call(
    messages: List[dict],
    temperature: float = Config.LLM_TEMPERATURE,
    max_tokens: int = Config.LLM_MAX_TOKENS,
    strip_think: bool = True,
    extra_body: Optional[Dict] = None,
) -> str:
    payload = _build_payload(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        extra_body=extra_body,
    )
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(Config.LLM_API_URL, json=payload, headers=_build_headers())
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"] or ""
            if strip_think:
                content = _strip_think_blocks(content)
            return content.strip()
    except Exception as exc:
        logger.error(f"LLM 调用失败: {exc}")
        raise


async def llm_stream_tools(
    messages: List[dict],
    tools: List[Dict],
    temperature: float = Config.LLM_TEMPERATURE,
    max_tokens: int = Config.LLM_MAX_TOKENS,
    extra_body: Optional[Dict] = None,
    enable_thinking: bool = False,
) -> AsyncIterator[Dict]:
    """支持工具调用的流式生成器。

    输出事件流：
      {"type": "reasoning_delta", "content": "..."}      # 模型推理增量（不展示给最终用户）
      {"type": "reasoning_done"}                          # 推理结束、即将进入正式输出
      {"type": "content_delta", "content": "..."}        # 文本 token 增量
      {"type": "tool_call_delta", "index": 0, ...}        # 工具调用增量（参数分片）
      {"type": "tool_call_done", "index": 0,
       "id": "...", "name": "...", "arguments_str": "..."}# 工具参数累积完毕
      {"type": "finish", "reason": "stop"|"tool_calls"}   # 本轮结束
    上层负责把累积好的 tool_call 解析 + 执行 + 把结果写回 messages 进入下一轮。

    enable_thinking=True 时（仅外部 API），模型会先进入 reasoning_content 阶段，
    然后再输出 content/tool_calls。reasoning 不计入答案，但需放大 max_tokens 预算。
    """
    payload = _build_payload(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body=extra_body,
    )
    payload["tools"] = tools
    if enable_thinking and Config.LLM_API_KEY:
        # DeepSeek-v4-flash: 打开思考模式 → 删除 thinking:disabled
        payload.pop("thinking", None)
    # tool_choice 默认 auto；如有需要可由 extra_body 覆盖

    # 累积每个 index 上的 tool_call
    tool_calls: Dict[int, Dict] = {}
    reasoning_active = False

    async with httpx.AsyncClient(timeout=240) as client:
        async with client.stream("POST", Config.LLM_API_URL, json=payload, headers=_build_headers()) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                logger.error(f"LLM API {resp.status_code} body: {body.decode('utf-8', errors='replace')[:2000]}")
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except Exception:
                    continue
                ch = data["choices"][0]
                delta = ch.get("delta") or {}
                finish_reason = ch.get("finish_reason")

                # 推理增量（DeepSeek reasoning model 专属）
                rc = delta.get("reasoning_content")
                if rc:
                    if not reasoning_active:
                        reasoning_active = True
                    yield {"type": "reasoning_delta", "content": rc}

                # 文本增量
                content = delta.get("content")
                if content:
                    if reasoning_active:
                        # 推理段已结束，开始正式回答
                        yield {"type": "reasoning_done"}
                        reasoning_active = False
                    yield {"type": "content_delta", "content": content}

                # 工具调用增量
                tcs = delta.get("tool_calls") or []
                if tcs and reasoning_active:
                    yield {"type": "reasoning_done"}
                    reasoning_active = False
                for tc in tcs:
                    idx = tc.get("index", 0)
                    bucket = tool_calls.setdefault(idx, {
                        "index": idx, "id": "", "name": "", "arguments": ""
                    })
                    if tc.get("id"):
                        bucket["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        bucket["name"] = fn["name"]
                    if "arguments" in fn:
                        bucket["arguments"] += fn["arguments"] or ""
                    yield {
                        "type": "tool_call_delta",
                        "index": idx,
                        "id": bucket["id"],
                        "name": bucket["name"],
                        "arguments_partial": fn.get("arguments", ""),
                    }

                if finish_reason:
                    if reasoning_active:
                        yield {"type": "reasoning_done"}
                        reasoning_active = False
                    # 把累积好的 tool_call 一次性 emit
                    for idx in sorted(tool_calls):
                        tc = tool_calls[idx]
                        yield {
                            "type": "tool_call_done",
                            "index": tc["index"],
                            "id": tc["id"],
                            "name": tc["name"],
                            "arguments_str": tc["arguments"],
                        }
                    yield {"type": "finish", "reason": finish_reason}
                    return


async def llm_stream(
    messages: List[dict],
    temperature: float = Config.LLM_TEMPERATURE,
    max_tokens: int = Config.LLM_MAX_TOKENS,
    strip_think: bool = True,
    extra_body: Optional[Dict] = None,
) -> AsyncIterator[str]:
    payload = _build_payload(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body=extra_body,
    )
    in_think = False
    think_buf = ""

    async with httpx.AsyncClient(timeout=180) as client:
        async with client.stream("POST", Config.LLM_API_URL, json=payload, headers=_build_headers()) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    delta = data["choices"][0].get("delta", {})
                    token = delta.get("content") or ""
                    if not token:
                        continue

                    if not strip_think:
                        yield token
                        continue

                    think_buf += token
                    while True:
                        if in_think:
                            end = think_buf.find("</think>")
                            if end == -1:
                                think_buf = think_buf[-32:]
                                break
                            think_buf = think_buf[end + len("</think>"):]
                            in_think = False
                        else:
                            start = think_buf.find("<think>")
                            if start == -1:
                                if think_buf:
                                    yield think_buf
                                    think_buf = ""
                                break
                            if start > 0:
                                yield think_buf[:start]
                            think_buf = think_buf[start + len("<think>"):]
                            in_think = True
                except Exception:
                    continue
