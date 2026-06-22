from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from models.schemas import Category, HitItem, RiskLevel

MODEL_NAME = "all-MiniLM-L6-v2"
SEMANTIC_THRESHOLD = 0.82
TOP_K = 10


@dataclass
class SemanticEntry:
    word_id: int
    original_word: str
    category: Category
    level: RiskLevel
    vector: Optional[np.ndarray] = None


class SemanticFilter:
    _instance: Optional["SemanticFilter"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(
        self,
        persist_directory: str = "./data/chroma",
        threshold: float = SEMANTIC_THRESHOLD,
    ) -> None:
        if getattr(self, "_initialized", False):
            return
        self._threshold = threshold
        self._persist_directory = persist_directory
        self._model = None
        self._chroma_collection = None
        self._entries: Dict[str, SemanticEntry] = {}
        self._size = 0
        self._ready = False
        self._init_lock = threading.Lock()
        self._initialized = True
        self._cosine = None

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return
        with self._init_lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(MODEL_NAME)
            except Exception:
                self._model = None
                raise

    def _ensure_chroma_ready(self) -> None:
        if self._chroma_collection is not None:
            return
        with self._init_lock:
            if self._chroma_collection is not None:
                return
            try:
                import chromadb
                from chromadb.config import Settings

                os.makedirs(self._persist_directory, exist_ok=True)
                client = chromadb.PersistentClient(
                    path=self._persist_directory,
                    settings=Settings(anonymized_telemetry=False),
                )
                try:
                    self._chroma_collection = client.get_collection(
                        name="moderation_semantic"
                    )
                except Exception:
                    self._chroma_collection = client.create_collection(
                        name="moderation_semantic",
                        metadata={"hnsw:space": "cosine"},
                    )
                count = self._chroma_collection.count()
                self._size = count
            except Exception:
                self._chroma_collection = None
                raise

    def is_ready(self) -> bool:
        return self._model is not None and self._chroma_collection is not None

    def initialize(self) -> None:
        if self._ready:
            return
        self._ensure_model_loaded()
        self._ensure_chroma_ready()
        self._ready = True

    @property
    def size(self) -> int:
        return self._size

    def clear(self) -> None:
        self._entries.clear()
        self._size = 0
        if self._chroma_collection is not None:
            try:
                existing_ids = self._chroma_collection.get(include=[])["ids"]
                if existing_ids:
                    for i in range(0, len(existing_ids), 5000):
                        batch = existing_ids[i : i + 5000]
                        self._chroma_collection.delete(ids=batch)
            except Exception:
                pass
        self._size = 0

    def _encode(self, texts: List[str]) -> np.ndarray:
        self._ensure_model_loaded()
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def add_word(
        self,
        word: str,
        category: Category,
        level: RiskLevel = RiskLevel.MEDIUM,
        word_id: Optional[int] = None,
    ) -> None:
        if not word:
            return
        self._ensure_model_loaded()
        self._ensure_chroma_ready()

        entry_id = str(word_id if word_id is not None else len(self._entries) + 1)

        variants = self._generate_variants(word)
        texts_to_encode = [word] + variants
        vectors = self._encode(texts_to_encode)

        ids = [f"{entry_id}_0"]
        documents = [word]
        metadatas = [
            {
                "original_word": word,
                "category": category.value,
                "level": level.value,
                "variant_idx": 0,
                "entry_id": entry_id,
            }
        ]
        vecs = [vectors[0].tolist()]

        for i, variant in enumerate(variants, start=1):
            ids.append(f"{entry_id}_{i}")
            documents.append(variant)
            metadatas.append(
                {
                    "original_word": word,
                    "category": category.value,
                    "level": level.value,
                    "variant_idx": i,
                    "entry_id": entry_id,
                }
            )
            vecs.append(vectors[i].tolist())

        try:
            self._chroma_collection.upsert(
                ids=ids, documents=documents, metadatas=metadatas, embeddings=vecs
            )
            self._entries[entry_id] = SemanticEntry(
                word_id=int(entry_id),
                original_word=word,
                category=category,
                level=level,
            )
            self._size = len(self._entries)
        except Exception:
            raise

    def build_from_list(
        self,
        words: List[Tuple[str, Category, RiskLevel, Optional[int]]],
    ) -> int:
        self._ensure_model_loaded()
        self._ensure_chroma_ready()
        self.clear()

        if not words:
            return 0

        batch_size = 32
        all_ids: List[str] = []
        all_docs: List[str] = []
        all_metas: List[dict] = []
        all_vectors: List[List[float]] = []

        for idx, (word, category, level, word_id) in enumerate(words):
            if not word:
                continue
            entry_id = str(word_id if word_id is not None else idx + 1)
            variants = self._generate_variants(word)
            texts_to_encode = [word] + variants
            vectors = self._encode(texts_to_encode)

            for vi, text in enumerate(texts_to_encode):
                all_ids.append(f"{entry_id}_{vi}")
                all_docs.append(text)
                all_metas.append(
                    {
                        "original_word": word,
                        "category": category.value,
                        "level": level.value,
                        "variant_idx": vi,
                        "entry_id": entry_id,
                    }
                )
                all_vectors.append(vectors[vi].tolist())

            self._entries[entry_id] = SemanticEntry(
                word_id=int(entry_id),
                original_word=word,
                category=category,
                level=level,
            )

            if len(all_ids) >= batch_size:
                self._flush_batch(all_ids, all_docs, all_metas, all_vectors)

        if all_ids:
            self._flush_batch(all_ids, all_docs, all_metas, all_vectors)

        self._size = len(self._entries)
        return self._size

    def _flush_batch(
        self,
        ids: List[str],
        docs: List[str],
        metas: List[dict],
        vecs: List[List[float]],
    ) -> None:
        try:
            self._chroma_collection.upsert(
                ids=ids, documents=docs, metadatas=metas, embeddings=vecs
            )
        except Exception:
            pass
        ids.clear()
        docs.clear()
        metas.clear()
        vecs.clear()

    def _generate_variants(self, word: str) -> List[str]:
        variants: List[str] = []
        if len(word) >= 2:
            for i in range(len(word) - 1):
                variants.append(word[: i + 1] + "…" + word[i + 1 :])
                variants.append(word[: i + 1] + "*" + word[i + 1 :])
                variants.append(word[: i + 1] + "x" + word[i + 1 :])
        return variants[:5]

    def match(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        if not text:
            return hits

        try:
            self._ensure_model_loaded()
            self._ensure_chroma_ready()
        except Exception:
            return hits

        snippets = self._split_into_snippets(text)
        if not snippets:
            return hits

        batch_vecs = self._encode([s[0] for s in snippets]).tolist()

        seen_entries = set()

        for snippet_idx, (snippet_text, snippet_start) in enumerate(snippets):
            try:
                query_vec = [batch_vecs[snippet_idx]]
                results = self._chroma_collection.query(
                    query_embeddings=query_vec,
                    n_results=min(TOP_K, max(1, self._size)),
                    include=["metadatas", "documents", "distances"],
                )
            except Exception:
                continue

            if not results or not results.get("ids"):
                continue

            for i in range(len(results["ids"][0])):
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]
                similarity = 1.0 - distance

                if similarity >= self._threshold:
                    entry_id = metadata.get("entry_id", "")
                    original_word = metadata.get("original_word", "")
                    category_str = metadata.get("category", "")
                    if entry_id in seen_entries:
                        continue
                    seen_entries.add(entry_id)

                    try:
                        category = Category(category_str)
                    except ValueError:
                        continue

                    position = self._find_approx_position(
                        text, snippet_text, snippet_start
                    )

                    hits.append(
                        HitItem(
                            word=f"{original_word}(语义)",
                            category=category,
                            position=position,
                            source="semantic",
                            similarity=round(float(similarity), 4),
                        )
                    )

        return hits

    def _split_into_snippets(self, text: str) -> List[Tuple[str, int]]:
        snippets: List[Tuple[str, int]] = []
        if len(text) <= 128:
            snippets.append((text, 0))
            return snippets

        window_size = 128
        step = 64
        for start in range(0, len(text), step):
            end = min(start + window_size, len(text))
            snippet = text[start:end]
            snippets.append((snippet, start))
            if end >= len(text):
                break
        return snippets

    def _find_approx_position(
        self, full_text: str, snippet: str, snippet_start: int
    ) -> int:
        idx = full_text.find(snippet, snippet_start)
        if idx >= 0:
            return idx
        return max(0, snippet_start)

    def delete_by_id(self, entry_id: int) -> bool:
        if self._chroma_collection is None:
            return False
        try:
            prefix = f"{entry_id}_"
            all_ids = self._chroma_collection.get(include=[])["ids"]
            to_delete = [mid for mid in all_ids if mid.startswith(prefix)]
            if to_delete:
                self._chroma_collection.delete(ids=to_delete)
            str_id = str(entry_id)
            if str_id in self._entries:
                del self._entries[str_id]
                self._size = len(self._entries)
            return True
        except Exception:
            return False
