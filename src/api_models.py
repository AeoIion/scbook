# -*- coding: utf-8 -*-
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    # 手动指定模块，None=自动识别
    module: Optional[Literal["concept", "case"]] = None


class SessionResponse(BaseModel):
    session_id: str


class BuildKBRequest(BaseModel):
    kb: Optional[Literal["all", "kb_raw", "kb_explained"]] = "all"
    skip_existing: bool = False


# ── 题库练习 ────────────────────────────────────────────────────────────────

class QuizGenerateRequest(BaseModel):
    # mode=chapter: 按章节抽块出题；mode=instruction: 按用户指令检索后出题
    mode: Literal["chapter", "instruction"]
    chapters: Optional[List[str]] = None        # mode=chapter 时使用，章节标题列表
    instruction: Optional[str] = None           # mode=instruction 时使用，自然语言指令
    qtype: Literal["mcq", "short"]              # 单次只出一种
    count: int = Field(default=1, ge=1, le=5)   # 1~5 道题
    # easy=单点知识；medium=跨节联系；hard=跨章统筹（参考材料范围更大）
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class QuizAnswerRequest(BaseModel):
    quiz_id: str
    question_id: str
    user_answer: str
