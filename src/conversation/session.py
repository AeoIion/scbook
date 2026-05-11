# -*- coding: utf-8 -*-
"""会话状态管理。"""
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class SessionState:
    session_id: str
    module: Optional[str] = None
    step: int = 0
    history: List[Dict[str, str]] = field(default_factory=list)
    collected_info: Dict[str, Any] = field(default_factory=dict)
    policy_topic: Optional[str] = None
    awaiting_purpose: bool = False
    awaiting_clarification: bool = False
    pending_question: Optional[str] = None
    pending_decision: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self.updated_at = datetime.now()

    def get_history_messages(self, max_turns: int = 10) -> List[Dict[str, str]]:
        return self.history[-(max_turns * 2):]

    def clear_clarification(self):
        self.awaiting_clarification = False
        self.pending_question = None
        self.pending_decision = {}


class SessionManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._sessions: Dict[str, SessionState] = {}
                cls._instance._rlock = threading.RLock()
            return cls._instance

    def create(self) -> SessionState:
        session_id = str(uuid.uuid4())
        state = SessionState(session_id=session_id)
        with self._rlock:
            self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> Optional[SessionState]:
        with self._rlock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str]) -> SessionState:
        if session_id:
            state = self.get(session_id)
            if state:
                return state
            # 内存里没有但前端传来了 session_id（例如重启后/点击历史）
            # 用这个 ID 创建状态并尝试从 DB 回灌历史，避免丢上下文
            return self._rehydrate_or_create(session_id)
        return self.create()

    def _rehydrate_or_create(self, session_id: str) -> SessionState:
        with self._rlock:
            state = SessionState(session_id=session_id)
            self._sessions[session_id] = state
        # 懒加载：尝试从 DB 把历史消息和 module 拉进内存
        try:
            from .persistence import conversation_store
            data = conversation_store.get_messages(session_id)
            if data:
                state.module = data.get("module")
                state.history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in data.get("messages", [])
                    if m.get("role") in ("user", "assistant")
                ]
        except Exception:
            pass
        return state

    def delete(self, session_id: str):
        with self._rlock:
            self._sessions.pop(session_id, None)

    def count(self) -> int:
        with self._rlock:
            return len(self._sessions)


session_manager = SessionManager()
