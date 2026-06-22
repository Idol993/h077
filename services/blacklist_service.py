from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Generator, List, Optional, Tuple

from engine.ac_filter import ACFilter
from engine.semantic_filter import SemanticFilter
from engine.trie_filter import TrieFilter
from models.schemas import (
    BatchImportError,
    BatchImportItem,
    BatchImportResponse,
    BatchToggleRequest,
    BatchToggleResponse,
    BlacklistExportItem,
    BlacklistItem,
    Category,
    CategoryStat,
    CATEGORY_LABELS,
    ModerationLog,
    ProcessingStats,
    RiskDistribution,
    RiskLevel,
    TopHitWord,
)

DB_PATH = "./data/moderation.db"
POLL_INTERVAL = 2.0
TOP_HIT_WORDS_LIMIT = 50


def _get_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class BlacklistService:
    _instance: Optional["BlacklistService"] = None
    _instance_lock: threading.Lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path: str = DB_PATH) -> None:
        if getattr(self, "_initialized", False):
            return
        self._db_path = db_path
        self._db_lock = threading.Lock()
        self._update_lock = threading.RLock()
        self._version: int = 0
        self._trie = TrieFilter()
        self._ac = ACFilter()
        self._semantic = SemanticFilter()
        self._bg_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._initialized = True
        self._on_update_callbacks: List = []
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()
        self._load_all()

    @property
    def version(self) -> int:
        return self._version

    @property
    def trie(self) -> TrieFilter:
        return self._trie

    @property
    def ac(self) -> ACFilter:
        return self._ac

    @property
    def semantic(self) -> SemanticFilter:
        return self._semantic

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _db_cursor(self) -> Generator[sqlite3.Cursor, None, None]:
        with self._db_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                yield cur
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._db_cursor() as cur:
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS blacklist (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    word TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT 'medium',
                    layer TEXT NOT NULL DEFAULT 'trie',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    sample_sentences TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_blacklist_category ON blacklist(category);
                CREATE INDEX IF NOT EXISTS idx_blacklist_enabled ON blacklist(enabled);
                CREATE INDEX IF NOT EXISTS idx_blacklist_layer ON blacklist(layer);

                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS moderation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT,
                    user_id TEXT,
                    content_preview TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    hit_categories TEXT,
                    hit_words TEXT,
                    processing_ms REAL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_logs_created ON moderation_logs(created_at);
                CREATE INDEX IF NOT EXISTS idx_logs_passed ON moderation_logs(passed);
                CREATE INDEX IF NOT EXISTS idx_logs_risk ON moderation_logs(risk_level);

                CREATE TABLE IF NOT EXISTS category_hourly_stats (
                    hour TEXT NOT NULL,
                    category TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    block_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (hour, category)
                );

                CREATE TABLE IF NOT EXISTS hourly_requests (
                    hour TEXT PRIMARY KEY,
                    total INTEGER NOT NULL DEFAULT 0,
                    passed INTEGER NOT NULL DEFAULT 0,
                    blocked INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS hit_word_daily_stats (
                    date TEXT NOT NULL,
                    canonical_word TEXT NOT NULL,
                    category TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    block_count INTEGER NOT NULL DEFAULT 0,
                    sample_word TEXT,
                    PRIMARY KEY (date, canonical_word, category)
                );

                CREATE TABLE IF NOT EXISTS risk_level_hourly_stats (
                    hour TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (hour, risk_level)
                );

                CREATE TABLE IF NOT EXISTS processing_hourly_samples (
                    hour TEXT NOT NULL,
                    bucket_idx INTEGER NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    sum_ms REAL NOT NULL DEFAULT 0,
                    min_ms REAL,
                    max_ms REAL,
                    samples TEXT,
                    PRIMARY KEY (hour, bucket_idx)
                );

                CREATE TABLE IF NOT EXISTS blacklist_operation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation TEXT NOT NULL,
                    word TEXT,
                    word_id INTEGER,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_op_log_created ON blacklist_operation_logs(created_at);
                """
            )

            cur.execute(
                "SELECT value FROM metadata WHERE key='version'"
            )
            row = cur.fetchone()
            if row is None:
                self._version = 1
                cur.execute(
                    "INSERT INTO metadata(key, value) VALUES('version', '1')"
                )
            else:
                self._version = int(row["value"])

            cur.execute("SELECT COUNT(*) as cnt FROM blacklist")
            if cur.fetchone()["cnt"] == 0:
                self._seed_default_words(cur)

    def _seed_default_words(self, cur: sqlite3.Cursor) -> None:
        seed = [
            ("法轮", Category.POLITICS.value, RiskLevel.BLOCK.value, "all"),
            ("法轮功", Category.POLITICS.value, RiskLevel.BLOCK.value, "all"),
            ("色情", Category.PORNOGRAPHY.value, RiskLevel.HIGH.value, "all"),
            ("黄片", Category.PORNOGRAPHY.value, RiskLevel.BLOCK.value, "all"),
            ("裸聊", Category.PORNOGRAPHY.value, RiskLevel.BLOCK.value, "all"),
            ("恐怖分子", Category.VIOLENCE.value, RiskLevel.BLOCK.value, "all"),
            ("自杀教程", Category.VIOLENCE.value, RiskLevel.BLOCK.value, "all"),
            ("代开票", Category.ADVERTISING.value, RiskLevel.HIGH.value, "all"),
            ("加微信", Category.ADVERTISING.value, RiskLevel.MEDIUM.value, "all"),
            ("傻逼", Category.INSULT.value, RiskLevel.HIGH.value, "all"),
            ("操你妈", Category.INSULT.value, RiskLevel.BLOCK.value, "all"),
            ("强奸", Category.PORNOGRAPHY.value, RiskLevel.BLOCK.value, "all"),
            ("微信", Category.ADVERTISING.value, RiskLevel.LOW.value, "ac"),
            ("VX", Category.ADVERTISING.value, RiskLevel.LOW.value, "ac"),
        ]
        now = _get_utc_now()
        cur.executemany(
            """
            INSERT INTO blacklist(word, category, level, layer, enabled, sample_sentences, created_at, updated_at)
            VALUES(?, ?, ?, ?, 1, NULL, ?, ?)
            """,
            [(w, c, l, ly, now, now) for w, c, l, ly in seed],
        )
        self._version += 1
        cur.execute(
            "UPDATE metadata SET value=? WHERE key='version'",
            (str(self._version),),
        )

    def _bump_version(self, cur: sqlite3.Cursor) -> None:
        self._version += 1
        cur.execute(
            "UPDATE metadata SET value=? WHERE key='version'",
            (str(self._version),),
        )

    def _log_operation(
        self,
        cur: sqlite3.Cursor,
        operation: str,
        word: Optional[str] = None,
        word_id: Optional[int] = None,
        details: Optional[dict] = None,
    ) -> None:
        now = _get_utc_now()
        details_str = json.dumps(details, ensure_ascii=False) if details else None
        cur.execute(
            """
            INSERT INTO blacklist_operation_logs(operation, word, word_id, details, created_at)
            VALUES(?, ?, ?, ?, ?)
            """,
            (operation, word, word_id, details_str, now),
        )

    def _read_version(self) -> int:
        with self._db_cursor() as cur:
            cur.execute(
                "SELECT value FROM metadata WHERE key='version'"
            )
            row = cur.fetchone()
            return int(row["value"]) if row else 0

    def _load_all(self) -> None:
        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT id, word, category, level, layer, enabled, sample_sentences
                FROM blacklist WHERE enabled = 1
                """
            )
            rows = cur.fetchall()

        trie_words: List[Tuple[str, Category, RiskLevel]] = []
        ac_words: List[Tuple[str, Category, RiskLevel]] = []
        sem_words: List[Tuple[str, Category, RiskLevel, Optional[int], Optional[List[str]]]] = []

        for row in rows:
            try:
                cat = Category(row["category"])
                lvl = RiskLevel(row["level"])
            except ValueError:
                continue

            layer = row["layer"]
            word = row["word"]
            wid = row["id"]
            samples_raw = row["sample_sentences"]
            samples: Optional[List[str]] = None
            if samples_raw:
                try:
                    samples = json.loads(samples_raw)
                except Exception:
                    samples = None

            if layer in ("trie", "all"):
                trie_words.append((word, cat, lvl))
            if layer in ("ac", "all"):
                ac_words.append((word, cat, lvl))
            if layer in ("semantic", "all"):
                sem_words.append((word, cat, lvl, wid, samples))

        with self._update_lock:
            self._trie.build_from_list(trie_words)
            self._ac.build_from_list(ac_words)

            try:
                self._semantic.initialize()
                self._semantic.build_from_list(sem_words)
            except Exception:
                traceback.print_exc()

    def start_background_watcher(self) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._stop_event.clear()
        self._bg_thread = threading.Thread(
            target=self._poll_loop, name="blacklist-watcher", daemon=True
        )
        self._bg_thread.start()

    def stop_background_watcher(self) -> None:
        self._stop_event.set()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=10)

    def _poll_loop(self) -> None:
        last_loaded_version = self._version
        while not self._stop_event.is_set():
            try:
                current = self._read_version()
                if current != last_loaded_version:
                    self._load_all()
                    last_loaded_version = self._version
                    for cb in self._on_update_callbacks:
                        try:
                            cb(last_loaded_version)
                        except Exception:
                            pass
            except Exception:
                traceback.print_exc()
            time.sleep(POLL_INTERVAL)

    def trigger_reload(self) -> None:
        with self._db_cursor() as cur:
            self._bump_version(cur)

    def list_items(
        self,
        category: Optional[Category] = None,
        layer: Optional[str] = None,
        enabled: Optional[bool] = None,
        keyword: Optional[str] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> Tuple[int, List[BlacklistItem]]:
        clauses: List[str] = ["1=1"]
        params: List = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer)
        if enabled is not None:
            clauses.append("enabled = ?")
            params.append(1 if enabled else 0)
        if keyword:
            clauses.append("word LIKE ?")
            params.append(f"%{keyword}%")

        where = " AND ".join(clauses)
        with self._db_cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) AS cnt FROM blacklist WHERE {where}", params
            )
            total = cur.fetchone()["cnt"]

            cur.execute(
                f"""
                SELECT id, word, category, level, layer, enabled, created_at, updated_at
                FROM blacklist
                WHERE {where}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            )
            rows = cur.fetchall()

        items: List[BlacklistItem] = []
        for r in rows:
            items.append(
                BlacklistItem(
                    id=r["id"],
                    word=r["word"],
                    category=Category(r["category"]),
                    level=RiskLevel(r["level"]),
                    layer=r["layer"],
                    enabled=bool(r["enabled"]),
                    created_at=datetime.fromisoformat(r["created_at"])
                    if r["created_at"]
                    else None,
                    updated_at=datetime.fromisoformat(r["updated_at"])
                    if r["updated_at"]
                    else None,
                )
            )
        return total, items

    def export_items(
        self,
        category: Optional[Category] = None,
        layer: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> List[BlacklistExportItem]:
        clauses: List[str] = ["1=1"]
        params: List = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if layer is not None:
            clauses.append("layer = ?")
            params.append(layer)
        if enabled is not None:
            clauses.append("enabled = ?")
            params.append(1 if enabled else 0)

        where = " AND ".join(clauses)
        with self._db_cursor() as cur:
            cur.execute(
                f"""
                SELECT word, category, level, layer, enabled
                FROM blacklist
                WHERE {where}
                ORDER BY category, word
                """,
                params,
            )
            rows = cur.fetchall()

        return [
            BlacklistExportItem(
                word=r["word"],
                category=Category(r["category"]),
                level=RiskLevel(r["level"]),
                layer=r["layer"],
                enabled=bool(r["enabled"]),
            )
            for r in rows
        ]

    def get_item(self, item_id: int) -> Optional[BlacklistItem]:
        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT id, word, category, level, layer, enabled, created_at, updated_at, sample_sentences
                FROM blacklist WHERE id = ?
                """,
                (item_id,),
            )
            r = cur.fetchone()
        if r is None:
            return None
        return BlacklistItem(
            id=r["id"],
            word=r["word"],
            category=Category(r["category"]),
            level=RiskLevel(r["level"]),
            layer=r["layer"],
            enabled=bool(r["enabled"]),
            created_at=datetime.fromisoformat(r["created_at"])
            if r["created_at"]
            else None,
            updated_at=datetime.fromisoformat(r["updated_at"])
            if r["updated_at"]
            else None,
        )

    def add_item(
        self,
        word: str,
        category: Category,
        level: RiskLevel = RiskLevel.MEDIUM,
        layer: str = "trie",
        enabled: bool = True,
        sample_sentences: Optional[List[str]] = None,
    ) -> Optional[BlacklistItem]:
        now = _get_utc_now()
        samples_json = (
            json.dumps(sample_sentences, ensure_ascii=False)
            if sample_sentences
            else None
        )
        with self._db_cursor() as cur:
            try:
                cur.execute(
                    """
                    INSERT INTO blacklist(word, category, level, layer, enabled, sample_sentences, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        word,
                        category.value,
                        level.value,
                        layer,
                        1 if enabled else 0,
                        samples_json,
                        now,
                        now,
                    ),
                )
                item_id = cur.lastrowid
                self._log_operation(cur, "add", word=word, word_id=item_id)
                self._bump_version(cur)
            except sqlite3.IntegrityError:
                return None

        return self.get_item(item_id) if item_id else None

    def batch_import(
        self, items: List[BatchImportItem], skip_duplicates: bool = False
    ) -> BatchImportResponse:
        errors: List[BatchImportError] = []
        success_count = 0
        now = _get_utc_now()

        existing_words: set = set()
        with self._db_cursor() as cur:
            cur.execute("SELECT word FROM blacklist")
            for r in cur.fetchall():
                existing_words.add(r["word"])

        with self._db_cursor() as cur:
            cur.execute("BEGIN")
            try:
                for idx, item in enumerate(items):
                    if not item.word or not item.word.strip():
                        errors.append(
                            BatchImportError(
                                index=idx, word=item.word or "", error="word cannot be empty"
                            )
                        )
                        continue
                    try:
                        Category(item.category.value)
                        RiskLevel(item.level.value)
                    except ValueError as e:
                        errors.append(
                            BatchImportError(
                                index=idx, word=item.word, error=f"invalid enum: {e}"
                            )
                        )
                        continue
                    if item.layer not in ("trie", "ac", "semantic", "all"):
                        errors.append(
                            BatchImportError(
                                index=idx, word=item.word, error="invalid layer"
                            )
                        )
                        continue
                    if item.word in existing_words:
                        if skip_duplicates:
                            errors.append(
                                BatchImportError(
                                    index=idx,
                                    word=item.word,
                                    error="duplicate (skipped)",
                                )
                            )
                            continue
                        errors.append(
                            BatchImportError(
                                index=idx, word=item.word, error="duplicate word"
                            )
                        )
                        cur.execute("ROLLBACK")
                        return BatchImportResponse(
                            success_count=0,
                            failed_count=len(items),
                            errors=errors,
                            version=self._version,
                        )

                    samples_json = (
                        json.dumps(item.sample_sentences, ensure_ascii=False)
                        if item.sample_sentences
                        else None
                    )
                    try:
                        cur.execute(
                            """
                            INSERT INTO blacklist(word, category, level, layer, enabled, sample_sentences, created_at, updated_at)
                            VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                item.word,
                                item.category.value,
                                item.level.value,
                                item.layer,
                                1 if item.enabled else 0,
                                samples_json,
                                now,
                                now,
                            ),
                        )
                        existing_words.add(item.word)
                        success_count += 1
                    except sqlite3.IntegrityError as e:
                        errors.append(
                            BatchImportError(
                                index=idx, word=item.word, error=f"db error: {e}"
                            )
                        )

                self._log_operation(
                    cur,
                    "batch_import",
                    details={"imported": success_count, "failed": len(errors)},
                )
                self._bump_version(cur)
                cur.execute("COMMIT")
            except Exception as e:
                cur.execute("ROLLBACK")
                raise e

        return BatchImportResponse(
            success_count=success_count,
            failed_count=len(errors),
            errors=errors,
            version=self._version,
        )

    def batch_toggle(self, req: BatchToggleRequest) -> BatchToggleResponse:
        not_found: List[int] = []
        updated_count = 0
        now = _get_utc_now()
        enabled_int = 1 if req.enabled else 0

        with self._db_cursor() as cur:
            cur.execute("BEGIN")
            try:
                for wid in req.ids:
                    cur.execute(
                        "SELECT id FROM blacklist WHERE id = ?", (wid,)
                    )
                    if cur.fetchone() is None:
                        not_found.append(wid)
                        continue
                    cur.execute(
                        "UPDATE blacklist SET enabled=?, updated_at=? WHERE id=?",
                        (enabled_int, now, wid),
                    )
                    if cur.rowcount > 0:
                        updated_count += 1

                self._log_operation(
                    cur,
                    "batch_toggle",
                    details={
                        "enabled": req.enabled,
                        "updated": updated_count,
                        "not_found": not_found,
                    },
                )
                self._bump_version(cur)
                cur.execute("COMMIT")
            except Exception as e:
                cur.execute("ROLLBACK")
                raise e

        return BatchToggleResponse(
            updated_count=updated_count,
            not_found_ids=not_found,
            version=self._version,
        )

    def update_item(
        self,
        item_id: int,
        category: Optional[Category] = None,
        level: Optional[RiskLevel] = None,
        layer: Optional[str] = None,
        enabled: Optional[bool] = None,
        sample_sentences: Optional[List[str]] = None,
    ) -> Optional[BlacklistItem]:
        sets: List[str] = []
        params: List = []
        now = _get_utc_now()
        if category is not None:
            sets.append("category = ?")
            params.append(category.value)
        if level is not None:
            sets.append("level = ?")
            params.append(level.value)
        if layer is not None:
            sets.append("layer = ?")
            params.append(layer)
        if enabled is not None:
            sets.append("enabled = ?")
            params.append(1 if enabled else 0)
        if sample_sentences is not None:
            sets.append("sample_sentences = ?")
            params.append(json.dumps(sample_sentences, ensure_ascii=False))
        if not sets:
            return self.get_item(item_id)
        sets.append("updated_at = ?")
        params.append(now)
        params.append(item_id)

        with self._db_cursor() as cur:
            cur.execute(
                f"UPDATE blacklist SET {', '.join(sets)} WHERE id = ?", params
            )
            if cur.rowcount == 0:
                return None
            self._log_operation(cur, "update", word_id=item_id)
            self._bump_version(cur)
        return self.get_item(item_id)

    def delete_item(self, item_id: int) -> bool:
        word = None
        with self._db_cursor() as cur:
            cur.execute("SELECT word FROM blacklist WHERE id = ?", (item_id,))
            r = cur.fetchone()
            if r:
                word = r["word"]
            cur.execute("DELETE FROM blacklist WHERE id = ?", (item_id,))
            deleted = cur.rowcount > 0
            if deleted:
                self._log_operation(cur, "delete", word=word, word_id=item_id)
                self._bump_version(cur)
        if deleted:
            try:
                self._semantic.initialize()
                self._semantic.delete_by_id(item_id)
            except Exception:
                pass
        return deleted

    def log_moderation(
        self,
        content: str,
        passed: bool,
        risk_level: RiskLevel,
        hit_categories: List[Category],
        hit_words: Optional[List[Tuple[str, str, Category]]] = None,
        processing_ms: Optional[float] = None,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        now = _get_utc_now()
        hour_key = now[:13] + ":00:00"
        date_key = now[:10]
        preview = content[:200]
        cat_csv = ",".join(c.value for c in hit_categories)
        hit_words_json = (
            json.dumps([{"w": w, "c": cw, "cat": c.value} for w, cw, c in hit_words], ensure_ascii=False)
            if hit_words
            else None
        )

        bucket_idx = 0
        if processing_ms is not None:
            bucket_idx = int(processing_ms / 50.0) % 100

        with self._db_cursor() as cur:
            cur.execute(
                """
                INSERT INTO moderation_logs(
                    request_id, user_id, content_preview, passed, risk_level,
                    hit_categories, hit_words, processing_ms, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    user_id,
                    preview,
                    1 if passed else 0,
                    risk_level.value,
                    cat_csv,
                    hit_words_json,
                    processing_ms,
                    now,
                ),
            )

            cur.execute(
                """
                INSERT INTO hourly_requests(hour, total, passed, blocked)
                VALUES(?, 1, ?, ?)
                ON CONFLICT(hour) DO UPDATE SET
                    total = total + 1,
                    passed = passed + excluded.passed,
                    blocked = blocked + excluded.blocked
                """,
                (hour_key, 1 if passed else 0, 0 if passed else 1),
            )

            for cat in hit_categories:
                is_block = 1 if risk_level in (RiskLevel.HIGH, RiskLevel.BLOCK) else 0
                cur.execute(
                    """
                    INSERT INTO category_hourly_stats(hour, category, hit_count, block_count)
                    VALUES(?, ?, 1, ?)
                    ON CONFLICT(hour, category) DO UPDATE SET
                        hit_count = hit_count + 1,
                        block_count = block_count + excluded.block_count
                    """,
                    (hour_key, cat.value, is_block),
                )

            cur.execute(
                """
                INSERT INTO risk_level_hourly_stats(hour, risk_level, count)
                VALUES(?, ?, 1)
                ON CONFLICT(hour, risk_level) DO UPDATE SET
                    count = count + 1
                """,
                (hour_key, risk_level.value),
            )

            if processing_ms is not None:
                cur.execute(
                    """
                    INSERT INTO processing_hourly_samples(
                        hour, bucket_idx, count, sum_ms, min_ms, max_ms, samples
                    ) VALUES(?, ?, 1, ?, ?, ?, ?)
                    ON CONFLICT(hour, bucket_idx) DO UPDATE SET
                        count = count + 1,
                        sum_ms = sum_ms + excluded.sum_ms,
                        min_ms = CASE WHEN excluded.min_ms < processing_hourly_samples.min_ms
                                    THEN excluded.min_ms ELSE processing_hourly_samples.min_ms END,
                        max_ms = CASE WHEN excluded.max_ms > processing_hourly_samples.max_ms
                                    THEN excluded.max_ms ELSE processing_hourly_samples.max_ms END,
                        samples = excluded.samples
                    """,
                    (
                        hour_key,
                        bucket_idx,
                        processing_ms,
                        processing_ms,
                        processing_ms,
                        json.dumps([processing_ms]),
                    ),
                )

            if hit_words:
                seen_canonical = set()
                for original_word, canonical_word, cat in hit_words:
                    key = (date_key, canonical_word, cat.value)
                    if key in seen_canonical:
                        continue
                    seen_canonical.add(key)
                    is_block = (
                        1 if risk_level in (RiskLevel.HIGH, RiskLevel.BLOCK) else 0
                    )
                    cur.execute(
                        """
                        INSERT INTO hit_word_daily_stats(
                            date, canonical_word, category, hit_count, block_count, sample_word
                        ) VALUES(?, ?, ?, 1, ?, ?)
                        ON CONFLICT(date, canonical_word, category) DO UPDATE SET
                            hit_count = hit_count + 1,
                            block_count = block_count + excluded.block_count,
                            sample_word = excluded.sample_word
                        """,
                        (
                            date_key,
                            canonical_word,
                            cat.value,
                            is_block,
                            original_word[:50],
                        ),
                    )

    def get_hourly_stats(
        self, from_dt: datetime, to_dt: datetime
    ) -> Dict:
        from_str = from_dt.strftime("%Y-%m-%dT%H:00:00")
        to_str = to_dt.strftime("%Y-%m-%dT%H:59:59")

        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT hour, total, passed, blocked
                FROM hourly_requests
                WHERE hour BETWEEN ? AND ?
                ORDER BY hour ASC
                """,
                (from_str, to_str),
            )
            hourly = {r["hour"]: dict(r) for r in cur.fetchall()}

            cur.execute(
                """
                SELECT hour, category, hit_count, block_count
                FROM category_hourly_stats
                WHERE hour BETWEEN ? AND ?
                ORDER BY hour ASC, category ASC
                """,
                (from_str, to_str),
            )
            cat_rows = cur.fetchall()

            cur.execute(
                """
                SELECT category,
                       SUM(hit_count) AS hit_count,
                       SUM(block_count) AS block_count
                FROM category_hourly_stats
                WHERE hour BETWEEN ? AND ?
                GROUP BY category
                """,
                (from_str, to_str),
            )
            aggregate = {r["category"]: dict(r) for r in cur.fetchall()}

        return {
            "hourly_requests": hourly,
            "category_hourly": cat_rows,
            "category_aggregate": aggregate,
        }

    def get_top_hit_words(
        self, from_dt: datetime, to_dt: datetime, limit: int = 20
    ) -> List[TopHitWord]:
        from_str = from_dt.strftime("%Y-%m-%d")
        to_str = to_dt.strftime("%Y-%m-%d")

        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT canonical_word, category, sample_word,
                       SUM(hit_count) as hit_count,
                       SUM(block_count) as block_count
                FROM hit_word_daily_stats
                WHERE date BETWEEN ? AND ?
                GROUP BY canonical_word, category, sample_word
                ORDER BY hit_count DESC, block_count DESC
                LIMIT ?
                """,
                (from_str, to_str, limit),
            )
            rows = cur.fetchall()

        result: List[TopHitWord] = []
        for r in rows:
            try:
                cat = Category(r["category"])
            except ValueError:
                continue
            result.append(
                TopHitWord(
                    word=r["sample_word"] or r["canonical_word"],
                    canonical_word=r["canonical_word"],
                    category=cat,
                    label=CATEGORY_LABELS.get(cat, cat.value),
                    hit_count=int(r["hit_count"]),
                    block_count=int(r["block_count"]),
                )
            )
        return result

    def get_risk_distribution(
        self, from_dt: datetime, to_dt: datetime
    ) -> List[RiskDistribution]:
        from_str = from_dt.strftime("%Y-%m-%dT%H:00:00")
        to_str = to_dt.strftime("%Y-%m-%dT%H:59:59")

        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT risk_level, SUM(count) as total
                FROM risk_level_hourly_stats
                WHERE hour BETWEEN ? AND ?
                GROUP BY risk_level
                """,
                (from_str, to_str),
            )
            rows = cur.fetchall()

        total_all = sum(int(r["total"]) for r in rows)
        result: List[RiskDistribution] = []
        for lvl in RiskLevel:
            count = 0
            for r in rows:
                if r["risk_level"] == lvl.value:
                    count = int(r["total"])
                    break
            ratio = count / total_all if total_all > 0 else 0.0
            result.append(
                RiskDistribution(
                    level=lvl,
                    label=lvl.value,
                    count=count,
                    ratio=round(ratio, 6),
                )
            )
        return result

    def get_processing_stats(
        self, from_dt: datetime, to_dt: datetime
    ) -> Optional[ProcessingStats]:
        from_str = from_dt.strftime("%Y-%m-%dT%H:00:00")
        to_str = to_dt.strftime("%Y-%m-%dT%H:59:59")

        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT count, sum_ms, min_ms, max_ms, samples
                FROM processing_hourly_samples
                WHERE hour BETWEEN ? AND ?
                """,
                (from_str, to_str),
            )
            rows = cur.fetchall()

        if not rows:
            return None

        total_count = 0
        total_sum = 0.0
        all_samples: List[float] = []
        for r in rows:
            total_count += int(r["count"])
            total_sum += float(r["sum_ms"])
            if r["samples"]:
                try:
                    all_samples.extend(json.loads(r["samples"]))
                except Exception:
                    pass

        if total_count == 0:
            return None

        avg = total_sum / total_count
        if not all_samples:
            return ProcessingStats(
                avg_processing_ms=round(avg, 4),
                p50_processing_ms=round(avg, 4),
                p95_processing_ms=round(avg * 1.5, 4),
                p99_processing_ms=round(avg * 2.0, 4),
                total_samples=total_count,
            )

        return ProcessingStats(
            avg_processing_ms=round(avg, 4),
            p50_processing_ms=round(_percentile(all_samples, 0.5), 4),
            p95_processing_ms=round(_percentile(all_samples, 0.95), 4),
            p99_processing_ms=round(_percentile(all_samples, 0.99), 4),
            total_samples=total_count,
        )

    def get_hourly_processing(
        self, from_dt: datetime, to_dt: datetime
    ) -> Dict[str, Tuple[float, float]]:
        from_str = from_dt.strftime("%Y-%m-%dT%H:00:00")
        to_str = to_dt.strftime("%Y-%m-%dT%H:59:59")

        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT hour, COUNT, sum_ms, samples
                FROM processing_hourly_samples
                WHERE hour BETWEEN ? AND ?
                """,
                (from_str, to_str),
            )
            rows = cur.fetchall()

        hour_stats: Dict[str, Dict] = {}
        for r in rows:
            hour = r["hour"]
            if hour not in hour_stats:
                hour_stats[hour] = {"count": 0, "sum": 0.0, "samples": []}
            hour_stats[hour]["count"] += int(r["count"])
            hour_stats[hour]["sum"] += float(r["sum_ms"])
            if r["samples"]:
                try:
                    hour_stats[hour]["samples"].extend(json.loads(r["samples"]))
                except Exception:
                    pass

        result: Dict[str, Tuple[float, float]] = {}
        for hour, data in hour_stats.items():
            avg = data["sum"] / data["count"] if data["count"] > 0 else 0.0
            p95 = (
                _percentile(data["samples"], 0.95)
                if data["samples"]
                else avg
            )
            result[hour] = (round(avg, 4), round(p95, 4))
        return result

    def aggregate_overall(
        self, from_dt: datetime, to_dt: datetime
    ) -> Tuple[int, int, int]:
        from_str = from_dt.strftime("%Y-%m-%dT%H:00:00")
        to_str = to_dt.strftime("%Y-%m-%dT%H:59:59")
        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(SUM(total), 0) AS total,
                       COALESCE(SUM(passed), 0) AS passed,
                       COALESCE(SUM(blocked), 0) AS blocked
                FROM hourly_requests
                WHERE hour BETWEEN ? AND ?
                """,
                (from_str, to_str),
            )
            r = cur.fetchone()
        return int(r["total"]), int(r["passed"]), int(r["blocked"])

    def get_category_stats(
        self, from_dt: datetime, to_dt: datetime
    ) -> List[CategoryStat]:
        stats_raw = self.get_hourly_stats(from_dt, to_dt)["category_aggregate"]
        result: List[CategoryStat] = []
        for cat in Category:
            row = stats_raw.get(cat.value, {})
            result.append(
                CategoryStat(
                    category=cat,
                    label=CATEGORY_LABELS.get(cat, cat.value),
                    hit_count=int(row.get("hit_count", 0)),
                    block_count=int(row.get("block_count", 0)),
                )
            )
        return result

    def add_update_callback(self, cb) -> None:
        self._on_update_callbacks.append(cb)
