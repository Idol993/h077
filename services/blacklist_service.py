from __future__ import annotations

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
    BlacklistItem,
    Category,
    CategoryStat,
    ModerationLog,
    RiskLevel,
)

DB_PATH = "./data/moderation.db"
POLL_INTERVAL = 5.0


def _get_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        ]
        now = _get_utc_now()
        cur.executemany(
            """
            INSERT INTO blacklist(word, category, level, layer, enabled, created_at, updated_at)
            VALUES(?, ?, ?, ?, 1, ?, ?)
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
                SELECT id, word, category, level, layer, enabled
                FROM blacklist WHERE enabled = 1
                """
            )
            rows = cur.fetchall()

        trie_words: List[Tuple[str, Category, RiskLevel]] = []
        ac_words: List[Tuple[str, Category, RiskLevel]] = []
        sem_words: List[Tuple[str, Category, RiskLevel, Optional[int]]] = []

        for row in rows:
            try:
                cat = Category(row["category"])
                lvl = RiskLevel(row["level"])
            except ValueError:
                continue

            layer = row["layer"]
            word = row["word"]
            wid = row["id"]

            if layer in ("trie", "all"):
                trie_words.append((word, cat, lvl))
            if layer in ("ac", "all"):
                ac_words.append((word, cat, lvl))
            if layer in ("semantic", "all"):
                sem_words.append((word, cat, lvl, wid))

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

    def get_item(self, item_id: int) -> Optional[BlacklistItem]:
        with self._db_cursor() as cur:
            cur.execute(
                """
                SELECT id, word, category, level, layer, enabled, created_at, updated_at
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
    ) -> Optional[BlacklistItem]:
        now = _get_utc_now()
        with self._db_cursor() as cur:
            try:
                cur.execute(
                    """
                    INSERT INTO blacklist(word, category, level, layer, enabled, created_at, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        word,
                        category.value,
                        level.value,
                        layer,
                        1 if enabled else 0,
                        now,
                        now,
                    ),
                )
                item_id = cur.lastrowid
                self._bump_version(cur)
            except sqlite3.IntegrityError:
                return None

        return self.get_item(item_id) if item_id else None

    def update_item(
        self,
        item_id: int,
        category: Optional[Category] = None,
        level: Optional[RiskLevel] = None,
        layer: Optional[str] = None,
        enabled: Optional[bool] = None,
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
            self._bump_version(cur)
        return self.get_item(item_id)

    def delete_item(self, item_id: int) -> bool:
        with self._db_cursor() as cur:
            cur.execute("DELETE FROM blacklist WHERE id = ?", (item_id,))
            deleted = cur.rowcount > 0
            if deleted:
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
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        now = _get_utc_now()
        hour_key = now[:13] + ":00:00"
        preview = content[:200]
        cat_json = ",".join(c.value for c in hit_categories)

        with self._db_cursor() as cur:
            cur.execute(
                """
                INSERT INTO moderation_logs(
                    request_id, user_id, content_preview, passed, risk_level,
                    hit_categories, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    user_id,
                    preview,
                    1 if passed else 0,
                    risk_level.value,
                    cat_json,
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
        _, _, agg = (
            self._version,
            self._version,
            self.aggregate_overall(from_dt, to_dt),
        )
        stats_raw = self.get_hourly_stats(from_dt, to_dt)["category_aggregate"]
        result: List[CategoryStat] = []
        for cat in Category:
            row = stats_raw.get(cat.value, {})
            result.append(
                CategoryStat(
                    category=cat,
                    label=cat.value,
                    hit_count=int(row.get("hit_count", 0)),
                    block_count=int(row.get("block_count", 0)),
                )
            )
        return result

    def add_update_callback(self, cb) -> None:
        self._on_update_callbacks.append(cb)
