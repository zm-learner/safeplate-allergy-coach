"""Persistent session/memory backends, local vector store, and async memory consolidation."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions import DatabaseSessionService, VertexAiSessionService
from google.genai import types

from safeplate_agent.config import Settings, get_settings
from safeplate_agent.observability import (
    configure_distributed_tracing,
    configure_structured_logging,
)
from safeplate_agent.pii_redactor import PiiRedactor, get_pii_redactor

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _text_to_vector(text: str) -> dict[str, float]:
    """Deterministic bag-of-tokens L2-normalized vector for zero-dependency semantic search."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return {}
    counts = Counter(tokens)
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {tok: cnt / norm for tok, cnt in counts.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()).intersection(vec_b.keys())
    return sum(vec_a[k] * vec_b[k] for k in common)


class PersistentAllergyMemoryStore:
    """SQLite persistent store for household allergy profiles, memories, and recipe vectors."""

    def __init__(
        self,
        db_path: str | None = None,
        catalog_path: str | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        settings = get_settings()
        self.db_path = Path(db_path or settings.memory_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.catalog_path = Path(catalog_path or settings.catalog_path)
        self._redactor = redactor or get_pii_redactor()
        self._init_schema()
        self._seed_recipe_vectors()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS household_profiles (
                    household_id TEXT PRIMARY KEY,
                    allergens_json TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    avoid_may_contain INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS consolidated_memories (
                    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recipe_vectors (
                    recipe_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    meal_type TEXT NOT NULL,
                    prep_minutes INTEGER NOT NULL,
                    allergens_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );
                """
            )

    def _seed_recipe_vectors(self) -> None:
        if not self.catalog_path.exists():
            return
        catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        with self._connect() as conn:
            for recipe in catalog.get("recipes", []):
                corpus = " ".join(
                    [
                        recipe["title"],
                        recipe["meal_type"],
                        " ".join(recipe.get("tags", [])),
                        " ".join(recipe.get("ingredients", [])),
                        recipe.get("cross_contact_notes", ""),
                    ]
                )
                vector = _text_to_vector(corpus)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO recipe_vectors (
                        recipe_id, title, meal_type, prep_minutes,
                        allergens_json, payload_json, embedding_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recipe["recipe_id"],
                        recipe["title"],
                        recipe["meal_type"],
                        int(recipe["prep_minutes"]),
                        json.dumps(recipe.get("allergens_present", [])),
                        json.dumps(recipe),
                        json.dumps(vector),
                    ),
                )

    def upsert_household_profile(
        self,
        *,
        household_id: str,
        allergens: list[str],
        severity: str,
        avoid_may_contain: bool,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist a de-identified household allergy profile after active PII redaction."""
        safe_notes = self._redactor.redact_text(notes)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO household_profiles
                    (household_id, allergens_json, severity, avoid_may_contain, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    household_id,
                    json.dumps(sorted(set(allergens))),
                    severity,
                    1 if avoid_may_contain else 0,
                    safe_notes,
                    now,
                ),
            )
        return {
            "household_id": household_id,
            "allergens": sorted(set(allergens)),
            "severity": severity,
            "avoid_may_contain": avoid_may_contain,
            "notes": safe_notes,
            "updated_at": now,
        }

    def get_household_profile(self, household_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM household_profiles WHERE household_id = ?",
                (household_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "household_id": row["household_id"],
            "allergens": json.loads(row["allergens_json"]),
            "severity": row["severity"],
            "avoid_may_contain": bool(row["avoid_may_contain"]),
            "notes": row["notes"],
            "updated_at": row["updated_at"],
        }

    def semantic_search_recipes(
        self,
        *,
        excluded_allergens: list[str],
        meal_type: str = "any",
        query: str = "",
        max_prep_minutes: int = 60,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Vector-ranked recipe retrieval strictly filtering out excluded allergens."""
        excluded = {a.lower() for a in excluded_allergens}
        query_vec = _text_to_vector(query) if query else {}

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM recipe_vectors").fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            present = {a.lower() for a in json.loads(row["allergens_json"])}
            if excluded.intersection(present):
                continue
            if meal_type != "any" and row["meal_type"].lower() != meal_type.lower():
                continue
            if int(row["prep_minutes"]) > max_prep_minutes:
                continue
            recipe = json.loads(row["payload_json"])
            vec = json.loads(row["embedding_json"])
            sim = _cosine_similarity(query_vec, vec) if query_vec else 1.0
            recipe["relevance_score"] = round(sim, 4)
            scored.append((sim, recipe))

        scored.sort(key=lambda item: (-item[0], item[1]["prep_minutes"], item[1]["recipe_id"]))
        return [item[1] for item in scored[:limit]]

    def store_consolidated_memory(
        self, *, session_id: str, user_id: str, summary: str
    ) -> int:
        """Persist a PII-scrubbed session memory summary with its vector embedding."""
        safe_summary = self._redactor.redact_text(summary)
        vec = _text_to_vector(safe_summary)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO consolidated_memories
                    (session_id, user_id, summary, embedding_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, user_id, safe_summary, json.dumps(vec), now),
            )
            return int(cursor.lastrowid)

    def retrieve_relevant_memories(
        self, *, user_id: str, query: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        query_vec = _text_to_vector(query)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM consolidated_memories WHERE user_id = ? "
                "ORDER BY memory_id DESC LIMIT 50",
                (user_id,),
            ).fetchall()
        ranked: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            vec = json.loads(row["embedding_json"])
            score = _cosine_similarity(query_vec, vec) if query_vec else 1.0
            ranked.append(
                (
                    score,
                    {
                        "memory_id": row["memory_id"],
                        "session_id": row["session_id"],
                        "summary": row["summary"],
                        "created_at": row["created_at"],
                        "similarity": round(score, 4),
                    },
                )
            )
        ranked.sort(key=lambda pair: -pair[0])
        return [pair[1] for pair in ranked[:limit]]


def create_persistent_session_service(
    settings: Settings | None = None,
) -> DatabaseSessionService | VertexAiSessionService:
    """Create a persistent ADK SessionService (DatabaseSessionService or VertexAiSessionService)."""
    cfg = settings or get_settings()
    if cfg.session_backend.lower() == "vertex_ai" and cfg.agent_engine_id:
        return VertexAiSessionService(
            project=cfg.project_id or None,
            location=cfg.location or None,
            agent_engine_id=cfg.agent_engine_id,
        )
    if cfg.session_db_url.startswith("sqlite"):
        db_file = cfg.session_db_url.split("///", 1)[-1]
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    return DatabaseSessionService(db_url=cfg.session_db_url)


def create_memory_bank_service(settings: Settings | None = None) -> Any | None:
    """Optional VertexAiMemoryBankService when deployed on Vertex AI Agent Engine."""
    cfg = settings or get_settings()
    if cfg.session_backend.lower() == "vertex_ai" and cfg.agent_engine_id:
        from google.adk.memory import VertexAiMemoryBankService

        return VertexAiMemoryBankService(
            project=cfg.project_id or None,
            location=cfg.location or None,
            agent_engine_id=cfg.agent_engine_id,
        )
    return None


async def consolidate_session_memory_async(
    *,
    store: PersistentAllergyMemoryStore,
    session_id: str,
    user_id: str,
    state_snapshot: dict[str, Any],
    memory_service: Any | None = None,
    session: Any | None = None,
) -> int:
    """Background async task consolidating de-identified preferences off the user turn."""
    logger = configure_structured_logging()
    tracer = configure_distributed_tracing()

    with tracer.start_as_current_span("safeplate.memory.consolidate_async") as span:
        span.set_attribute("safeplate.session_id", session_id)
        parts: list[str] = []
        for key in ("household_profile", "pantry_audit_summary", "draft_meal_plan"):
            val = state_snapshot.get(key)
            if val:
                parts.append(f"{key}: {str(val)[:250]}")
        summary = " | ".join(parts) or "Session turn completed with allergy safety audit."

        # Run SQLite write off the event loop so UI/API latency is never blocked.
        memory_id = await asyncio.to_thread(
            store.store_consolidated_memory,
            session_id=session_id,
            user_id=user_id,
            summary=summary,
        )

        # Also push asynchronously to Vertex AI Memory Bank when attached.
        if memory_service is not None and session is not None:
            try:
                await memory_service.add_session_to_memory(session)
            except Exception as exc:  # pragma: no cover - requires live Memory Bank
                logger.warning(
                    "Async Vertex AI Memory Bank ingestion skipped: %s",
                    exc,
                    extra={"event": "memory_bank_async_skip", "session_id": session_id},
                )

        logger.info(
            "Async background memory consolidation completed",
            extra={
                "event": "async_memory_consolidated",
                "session_id": session_id,
                "user_id": user_id,
                "status": "ok",
            },
        )
        return memory_id


_DEFAULT_STORE: PersistentAllergyMemoryStore | None = None


def get_memory_store() -> PersistentAllergyMemoryStore:
    """Return process-wide persistent SQLite allergy memory & recipe vector store."""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = PersistentAllergyMemoryStore()
    return _DEFAULT_STORE


class AsyncMemoryConsolidationPlugin(BasePlugin):
    """Schedules non-blocking background memory consolidation after root agent turns."""

    def __init__(
        self,
        name: str = "safeplate_async_memory_plugin",
        store: PersistentAllergyMemoryStore | None = None,
    ) -> None:
        super().__init__(name=name)
        self._store = store or get_memory_store()
        self.pending_tasks: set[asyncio.Task[Any]] = set()

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Fire-and-forget async memory consolidation when the coordinator finishes a turn."""
        if agent.name != "SafePlateCoordinator":
            return None

        inv = getattr(callback_context, "_invocation_context", None)
        session = getattr(inv, "session", None)
        memory_service = getattr(inv, "memory_service", None)
        session_id = getattr(session, "id", "local-session")
        user_id = getattr(session, "user_id", "local-user")
        state_snapshot = dict(getattr(callback_context, "state", {}) or {})

        task = asyncio.create_task(
            consolidate_session_memory_async(
                store=self._store,
                session_id=session_id,
                user_id=user_id,
                state_snapshot=state_snapshot,
                memory_service=memory_service,
                session=session,
            )
        )
        self.pending_tasks.add(task)
        task.add_done_callback(self.pending_tasks.discard)
        return None
