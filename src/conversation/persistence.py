# -*- coding: utf-8 -*-
"""对话历史持久化（PostgreSQL）。

两张表：
- scbook_conversations：每个会话一条（session_id, title, module, 时间戳）
- scbook_messages     ：每条消息一条（关联 session_id, role, content, sources）

会话 lazy-create：只在第一条用户消息进来时才插入 conversations 行。
删除会话级联清理 messages（ON DELETE CASCADE）。
"""
import json
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import psycopg
from psycopg.rows import dict_row
from loguru import logger

from ..config import Config

CONV_TABLE = "scbook_conversations"
MSG_TABLE = "scbook_messages"


class ConversationStore:
    def __init__(self):
        self._dsn = (
            f"host={Config.PG_HOST} port={Config.PG_PORT} "
            f"dbname={Config.PG_DB} user={Config.PG_USER}"
            + (f" password={Config.PG_PASSWORD}" if Config.PG_PASSWORD else "")
        )

    @contextmanager
    def _connect(self):
        with psycopg.connect(self._dsn, row_factory=dict_row) as conn:
            yield conn

    def ensure_schema(self):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {CONV_TABLE} (
                        session_id    UUID PRIMARY KEY,
                        title         TEXT NOT NULL DEFAULT '新对话',
                        module        TEXT,
                        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
                        updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
                        message_count INT NOT NULL DEFAULT 0,
                        deleted       BOOLEAN NOT NULL DEFAULT false
                    );
                """)
                cur.execute(f"CREATE INDEX IF NOT EXISTS {CONV_TABLE}_updated_idx ON {CONV_TABLE} (updated_at DESC) WHERE NOT deleted;")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {MSG_TABLE} (
                        id          BIGSERIAL PRIMARY KEY,
                        session_id  UUID NOT NULL REFERENCES {CONV_TABLE}(session_id) ON DELETE CASCADE,
                        role        TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
                        content     TEXT NOT NULL,
                        sources     JSONB,
                        trace       JSONB,
                        module      TEXT,
                        created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                    );
                """)
                # 已部署的实例：把 trace 列补上
                cur.execute(f"ALTER TABLE {MSG_TABLE} ADD COLUMN IF NOT EXISTS trace JSONB;")
                cur.execute(f"CREATE INDEX IF NOT EXISTS {MSG_TABLE}_session_idx ON {MSG_TABLE} (session_id, id);")
            conn.commit()
        logger.info(f"对话历史 schema 就绪（{CONV_TABLE}, {MSG_TABLE}）")

    def upsert_conversation(self, session_id: str, title: Optional[str] = None, module: Optional[str] = None):
        """首次出现 session_id 时插入；已存在则刷新 updated_at（和可选字段）。"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                # 标题只在首次插入时写；后续不覆盖（保留首条用户消息生成的标题）
                cur.execute(
                    f"""
                    INSERT INTO {CONV_TABLE} (session_id, title, module, updated_at)
                    VALUES (%s, COALESCE(%s, '新对话'), %s, now())
                    ON CONFLICT (session_id) DO UPDATE SET
                        updated_at = now(),
                        module = COALESCE(EXCLUDED.module, {CONV_TABLE}.module),
                        deleted = false;
                    """,
                    (session_id, title, module),
                )
            conn.commit()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: Optional[List[str]] = None,
        module: Optional[str] = None,
        trace: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {MSG_TABLE} (session_id, role, content, sources, trace, module)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        session_id, role, content,
                        json.dumps(sources, ensure_ascii=False) if sources else None,
                        json.dumps(trace, ensure_ascii=False) if trace else None,
                        module,
                    ),
                )
                msg_id = cur.fetchone()["id"]
                cur.execute(
                    f"UPDATE {CONV_TABLE} SET message_count = message_count + 1, updated_at = now() WHERE session_id = %s;",
                    (session_id,),
                )
            conn.commit()
        return msg_id

    def list_conversations(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT c.session_id::text AS session_id,
                           c.title,
                           c.module,
                           c.created_at,
                           c.updated_at,
                           c.message_count,
                           (SELECT content FROM {MSG_TABLE} m
                              WHERE m.session_id = c.session_id AND m.role = 'user'
                              ORDER BY m.id DESC LIMIT 1) AS last_user_msg
                    FROM {CONV_TABLE} c
                    WHERE NOT c.deleted AND c.message_count > 0
                    ORDER BY c.updated_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = cur.fetchall() or []
        # 序列化时间戳
        out = []
        for r in rows:
            out.append({
                "session_id": r["session_id"],
                "title": r["title"],
                "module": r["module"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                "message_count": r["message_count"],
                "preview": (r["last_user_msg"] or "")[:80],
            })
        return out

    def get_messages(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT session_id::text AS session_id, title, module, created_at, updated_at, message_count FROM {CONV_TABLE} WHERE session_id = %s AND NOT deleted;",
                    (session_id,),
                )
                conv = cur.fetchone()
                if not conv:
                    return None
                cur.execute(
                    f"SELECT id, role, content, sources, trace, module, created_at FROM {MSG_TABLE} WHERE session_id = %s ORDER BY id ASC;",
                    (session_id,),
                )
                msgs = cur.fetchall() or []
        return {
            "session_id": conv["session_id"],
            "title": conv["title"],
            "module": conv["module"],
            "created_at": conv["created_at"].isoformat() if conv["created_at"] else None,
            "updated_at": conv["updated_at"].isoformat() if conv["updated_at"] else None,
            "message_count": conv["message_count"],
            "messages": [
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "sources": m["sources"] or [],
                    "trace": m["trace"] or None,
                    "module": m["module"],
                    "created_at": m["created_at"].isoformat() if m["created_at"] else None,
                }
                for m in msgs
            ],
        }

    def delete_conversation(self, session_id: str, hard: bool = False) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if hard:
                    cur.execute(f"DELETE FROM {CONV_TABLE} WHERE session_id = %s;", (session_id,))
                else:
                    cur.execute(
                        f"UPDATE {CONV_TABLE} SET deleted = true WHERE session_id = %s AND NOT deleted;",
                        (session_id,),
                    )
                affected = cur.rowcount
            conn.commit()
        return affected > 0

    def update_title(self, session_id: str, title: str) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {CONV_TABLE} SET title = %s, updated_at = now() WHERE session_id = %s;",
                    (title, session_id),
                )
                affected = cur.rowcount
            conn.commit()
        return affected > 0


conversation_store = ConversationStore()


def make_title(first_user_message: str, max_chars: int = 28) -> str:
    """从第一条用户消息生成对话标题。简单截断，不调 LLM。"""
    text = (first_user_message or "").strip()
    text = text.split("\n", 1)[0]
    text = text.replace("?", "").replace("？", "")
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text or "新对话"
