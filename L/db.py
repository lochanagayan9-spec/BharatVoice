"""SQLite storage and verified scheme/session data access for BharatVoice."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "bharatvoice.db"


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(str(db_path or DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schemes (
                slug TEXT PRIMARY KEY,
                scheme_name TEXT NOT NULL,
                state TEXT NOT NULL,
                tags TEXT DEFAULT '',
                category TEXT DEFAULT '',
                details TEXT DEFAULT '',
                benefits TEXT DEFAULT '',
                eligibility_text TEXT DEFAULT '',
                exclusions TEXT DEFAULT '',
                application_process TEXT DEFAULT '',
                documents_required TEXT DEFAULT '',
                frequently_asked_questions TEXT DEFAULT '',
                steps_json TEXT DEFAULT '[]',
                documents_json TEXT DEFAULT '[]',
                eligibility_rules_json TEXT DEFAULT '{}',
                required_form_fields_json TEXT DEFAULT '[]',
                official_url TEXT NOT NULL,
                fallback_url TEXT NOT NULL,
                helpline TEXT NOT NULL,
                date_fetched TEXT NOT NULL,
                source_file TEXT DEFAULT '',
                local_pdf TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS user_sessions (
                session_id TEXT PRIMARY KEY,
                language TEXT DEFAULT 'en',
                initial_query TEXT DEFAULT '',
                profile_json TEXT DEFAULT '{}',
                selected_scheme_slug TEXT DEFAULT '',
                current_step TEXT DEFAULT 'language',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                language TEXT NOT NULL,
                payload_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def _deserialize_scheme(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["steps"] = json.loads(item.pop("steps_json", "[]") or "[]")
    item["documents"] = json.loads(item.pop("documents_json", "[]") or "[]")
    item["eligibility_rules"] = json.loads(item.pop("eligibility_rules_json", "{}") or "{}")
    item["required_form_fields"] = json.loads(
        item.pop("required_form_fields_json", "[]") or "[]"
    )
    return item


def list_schemes(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all verified schemes sorted alphabetically."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM schemes ORDER BY scheme_name ASC").fetchall()
        return [_deserialize_scheme(r) for r in rows]
    finally:
        conn.close()


def get_scheme(slug: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single verified scheme by slug."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM schemes WHERE slug = ?", (slug,)).fetchone()
        return _deserialize_scheme(row) if row else None
    finally:
        conn.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Enforce privacy policy: never persist Aadhaar or phone numbers."""
    blocked_keys = {"aadhaar", "aadhar", "phone", "mobile", "phone_number", "mobile_number"}
    return {k: v for k, v in profile.items() if k.lower() not in blocked_keys}


def get_or_create_session(session_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Load an existing session or initialize a fresh one."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM user_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            now = _utc_now()
            conn.execute(
                """
                INSERT INTO user_sessions (session_id, language, initial_query, profile_json, selected_scheme_slug, current_step, updated_at)
                VALUES (?, 'en', '', '{}', '', 'language', ?)
                """,
                (session_id, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM user_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()

        msgs = conn.execute(
            "SELECT role, text, language, payload_json, created_at FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()

        return {
            "session_id": row["session_id"],
            "language": row["language"],
            "initial_query": row["initial_query"],
            "profile": json.loads(row["profile_json"] or "{}"),
            "selected_scheme_slug": row["selected_scheme_slug"],
            "current_step": row["current_step"],
            "updated_at": row["updated_at"],
            "messages": [
                {
                    "role": m["role"],
                    "text": m["text"],
                    "language": m["language"],
                    "payload": json.loads(m["payload_json"] or "{}"),
                    "created_at": m["created_at"],
                }
                for m in msgs
            ],
        }
    finally:
        conn.close()


def update_session(
    session_id: str,
    *,
    language: str | None = None,
    initial_query: str | None = None,
    profile: dict[str, Any] | None = None,
    selected_scheme_slug: str | None = None,
    current_step: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Update persisted session state so page refreshes restore all user data."""
    current = get_or_create_session(session_id, db_path)
    merged_profile = dict(current["profile"])
    if profile is not None:
        merged_profile.update(_sanitize_profile(profile))

    new_language = language if language is not None else current["language"]
    new_query = initial_query if initial_query is not None else current["initial_query"]
    new_slug = (
        selected_scheme_slug
        if selected_scheme_slug is not None
        else current["selected_scheme_slug"]
    )
    new_step = current_step if current_step is not None else current["current_step"]

    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE user_sessions
            SET language = ?, initial_query = ?, profile_json = ?, selected_scheme_slug = ?, current_step = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (
                new_language,
                new_query,
                json.dumps(merged_profile, ensure_ascii=False),
                new_slug,
                new_step,
                _utc_now(),
                session_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return get_or_create_session(session_id, db_path)


def add_chat_message(
    session_id: str,
    role: str,
    text: str,
    language: str,
    payload: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> None:
    """Append a chat turn to the session history."""
    get_or_create_session(session_id, db_path)
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, text, language, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                text,
                language,
                json.dumps(payload or {}, ensure_ascii=False),
                _utc_now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()
