"""Persistent semantic moderation cache with a BERT-family sentence embedder."""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import struct
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Sequence

log = logging.getLogger(__name__)
EMBEDDING_DIMENSIONS = 384


class Embedder(Protocol):
    model_name: str

    def encode(self, text: str) -> Sequence[float]: ...


class BertSentenceEmbedder:
    """Lazy, mean-pooled embeddings from the BERT-based MiniLM sentence model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._device = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            from .classifier import pick_device

            self._device = pick_device(None)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self._device).eval()
            log.info("Semantic cache embedder ready: %s on %s", self.model_name, self._device)

    def encode(self, text: str) -> list[float]:
        import torch
        import torch.nn.functional as F

        self._load()
        encoded = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=256
        ).to(self._device)
        with torch.no_grad():
            hidden = self._model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            normalized = F.normalize(pooled, p=2, dim=1)
        return normalized[0].float().cpu().tolist()


@dataclass(frozen=True)
class CacheMatch:
    prompt: str
    response: str
    similarity: float
    created_at: str
    metadata: dict
    decision: dict | None = None


class SemanticResponseCache:
    """SQLite-backed vector store using exact cosine nearest-neighbor search."""

    def __init__(self, db_path: str | Path, embedder: Embedder):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.RLock()
        try:
            import sqlite_vec

            self._sqlite_vec = sqlite_vec
        except ImportError:  # tests and minimal installs retain the exact-scan fallback
            self._sqlite_vec = None
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS response_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    prompt_key TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    UNIQUE(namespace, prompt_key)
                )"""
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(response_cache)")}
            if "decision_json" not in columns:
                db.execute("ALTER TABLE response_cache ADD COLUMN decision_json TEXT")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_response_cache_namespace "
                "ON response_cache(namespace)"
            )
            if self._sqlite_vec is not None:
                try:
                    db.execute(
                        f"""CREATE VIRTUAL TABLE IF NOT EXISTS response_cache_vectors USING vec0(
                            namespace TEXT partition key,
                            embedding FLOAT[{EMBEDDING_DIMENSIONS}] distance_metric=cosine
                        )"""
                    )
                except sqlite3.Error as exc:
                    log.warning("sqlite-vec table unavailable; using exact SQLite cosine scan: %s", exc)
                    self._sqlite_vec = None
            if self._sqlite_vec is not None:
                indexed = {row[0] for row in db.execute("SELECT rowid FROM response_cache_vectors")}
                for cache_id, namespace, embedding in db.execute(
                    "SELECT id, namespace, embedding FROM response_cache"
                ):
                    if cache_id not in indexed:
                        db.execute(
                            "INSERT INTO response_cache_vectors(rowid, namespace, embedding) "
                            "VALUES (?, ?, ?)",
                            (cache_id, namespace, embedding),
                        )

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=10)
        try:
            if self._sqlite_vec is not None:
                try:
                    db.enable_load_extension(True)
                    self._sqlite_vec.load(db)
                except (AttributeError, sqlite3.Error, OSError) as exc:
                    log.warning("sqlite-vec unavailable; using exact SQLite cosine scan: %s", exc)
                    self._sqlite_vec = None
                finally:
                    try:
                        db.enable_load_extension(False)
                    except (AttributeError, sqlite3.Error):
                        pass
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _prompt_key(prompt: str) -> str:
        return " ".join(prompt.casefold().split())

    @staticmethod
    def _pack(vector: Sequence[float]) -> bytes:
        if not vector or any(not math.isfinite(float(x)) for x in vector):
            raise ValueError("embedding must contain finite values")
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(f"embedding must have {EMBEDDING_DIMENSIONS} dimensions")
        return struct.pack(f"<{len(vector)}f", *(float(x) for x in vector))

    @staticmethod
    def _unpack(blob: bytes) -> tuple[float, ...]:
        if len(blob) % 4:
            raise ValueError("stored embedding has an invalid byte length")
        return tuple(x[0] for x in struct.iter_unpack("<f", blob))

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != len(b) or not a:
            return -1.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if not norm_a or not norm_b:
            return -1.0
        return max(-1.0, min(1.0, dot / (norm_a * norm_b)))

    def lookup(
        self, prompt: str, namespace: str, threshold: float, *, decision_only: bool = False
    ) -> CacheMatch | None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("similarity threshold must be between 0 and 1")
        key = self._prompt_key(prompt)
        with self._lock, self._connect() as db:
            exact = db.execute(
                "SELECT prompt, response, created_at, metadata, decision_json FROM response_cache "
                "WHERE namespace = ? AND prompt_key = ?",
                (namespace, key),
            ).fetchone()
            if exact:
                metadata = json.loads(exact[3])
                if (metadata.get("safety_decision") in {"allow", "block"}
                        and (not decision_only or exact[4] is not None)):
                    saved_decision = json.loads(exact[4]) if exact[4] else None
                    return CacheMatch(exact[0], exact[1], 1.0, exact[2], metadata, saved_decision)

            query = tuple(float(x) for x in self.embedder.encode(prompt))
            if self._sqlite_vec is not None and not decision_only:
                neighbors = db.execute(
                    """SELECT rowid, distance FROM response_cache_vectors
                       WHERE embedding MATCH ? AND namespace = ? AND k = 1""",
                    (self._pack(query), namespace),
                ).fetchall()
                if not neighbors:
                    return None
                cache_id, distance = neighbors[0]
                row = db.execute(
                    "SELECT prompt, response, created_at, metadata, decision_json "
                    "FROM response_cache WHERE id = ? AND namespace = ?",
                    (cache_id, namespace),
                ).fetchone()
                if not row:
                    return None
                metadata = json.loads(row[3])
                similarity = max(-1.0, min(1.0, 1.0 - float(distance)))
                if (metadata.get("safety_decision") not in {"allow", "block"}
                        or (decision_only and row[4] is None) or similarity < threshold):
                    return None
                saved_decision = json.loads(row[4]) if row[4] else None
                return CacheMatch(row[0], row[1], similarity, row[2], metadata, saved_decision)
            rows = db.execute(
                "SELECT prompt, response, embedding, created_at, metadata, decision_json "
                "FROM response_cache WHERE namespace = ?",
                (namespace,),
            ).fetchall()

        best: CacheMatch | None = None
        for source_prompt, response, blob, created_at, raw_metadata, raw_decision in rows:
            metadata = json.loads(raw_metadata)
            # Legacy answer-only rows are ignored by decision-only lookups.
            if (metadata.get("safety_decision") not in {"allow", "block"}
                    or (decision_only and raw_decision is None)):
                continue
            similarity = self._cosine(query, self._unpack(blob))
            if similarity >= threshold and (best is None or similarity > best.similarity):
                saved_decision = json.loads(raw_decision) if raw_decision else None
                best = CacheMatch(source_prompt, response, similarity, created_at, metadata, saved_decision)
        return best

    def store(
        self,
        prompt: str,
        response: str,
        namespace: str,
        metadata: dict,
    ) -> None:
        if not prompt.strip() or not response.strip():
            raise ValueError("prompt and response must be non-empty")
        if metadata.get("safety_decision") != "allow":
            raise ValueError("only prompts that passed moderation can be cached")
        self._store(prompt, response, namespace, metadata, None)

    def store_decision(
        self, prompt: str, decision: dict, namespace: str, metadata: dict
    ) -> None:
        if not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if metadata.get("safety_decision") not in {"allow", "block"}:
            raise ValueError("safety decision must be allow or block")
        self._store(prompt, "", namespace, metadata, decision)

    def _store(self, prompt: str, response: str, namespace: str, metadata: dict,
               decision: dict | None) -> None:
        vector = self._pack(self.embedder.encode(prompt))
        created_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._lock, self._connect() as db:
            existing = db.execute(
                "SELECT id FROM response_cache WHERE namespace = ? AND prompt_key = ?",
                (namespace, self._prompt_key(prompt)),
            ).fetchone()
            if existing and self._sqlite_vec is not None:
                db.execute("DELETE FROM response_cache_vectors WHERE rowid = ?", (existing[0],))
            db.execute(
                """INSERT INTO response_cache
                    (namespace, prompt_key, prompt, response, embedding, created_at, metadata, decision_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(namespace, prompt_key) DO UPDATE SET
                    prompt=excluded.prompt, response=excluded.response,
                    embedding=excluded.embedding, created_at=excluded.created_at,
                    metadata=excluded.metadata, decision_json=excluded.decision_json""",
                (namespace, self._prompt_key(prompt), prompt, response, vector,
                 created_at, json.dumps(metadata, ensure_ascii=False),
                 json.dumps(decision, ensure_ascii=False) if decision is not None else None),
            )
            if self._sqlite_vec is not None:
                cache_id = db.execute(
                    "SELECT id FROM response_cache WHERE namespace = ? AND prompt_key = ?",
                    (namespace, self._prompt_key(prompt)),
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO response_cache_vectors(rowid, namespace, embedding) VALUES (?, ?, ?)",
                    (cache_id, namespace, vector),
                )
