from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import ahocorasick
from pypinyin import lazy_pinyin, Style

from models.schemas import Category, HitItem, RiskLevel


RADICAL_MAP: Dict[str, str] = {
    "氵": "水", "灬": "火", "忄": "心", "扌": "手", "讠": "言",
    "亻": "人", "彳": "行", "饣": "食", "纟": "丝", "钅": "金",
    "礻": "示", "衤": "衣", "刂": "刀", "阝": "阜", "卩": "节",
    "廴": "引", "辶": "走", "艹": "草", "宀": "屋", "冖": "盖",
    "穴": "穴", "冫": "冰", "勹": "包", "匚": "框", "凵": "凹",
    "厶": "私", "彐": "爪", "爿": "床", "疒": "病", "癶": "登",
    "虍": "虎", "虫": "虫", "衤": "衣", "覀": "西", "页": "页",
    "耒": "耕", "耳": "耳", "聿": "笔", "艮": "根", "羽": "羽",
    "糸": "丝", "攵": "反", "殳": "书", "牜": "牛", "爫": "爪",
    "月": "肉", "止": "止", "攴": "敲", "方": "方", "斤": "斤",
    "欠": "欠", "风": "风", "文": "文", "瓦": "瓦", "甘": "甘",
    "生": "生", "龙": "龙", "业": "业", "目": "目", "皮": "皮",
    "矛": "矛", "矢": "石", "示": "示", "罒": "网", "皿": "皿",
    "白": "白", "瓜": "瓜", "鸟": "鸟", "立": "立", "穴": "穴",
    "疋": "匹", "皮": "皮", "癶": "登", "矛": "矛", "矢": "矢",
}

SPLIT_CHAR_PATTERN = re.compile(
    r"[\u2E80-\u2EFF\u2F00-\u2FDF\u3000-\u303F\u4DC0-\u4DFF\u2000-\u206F\s]+"
)

NON_CJK_PATTERN = re.compile(r"[^\u4e00-\u9fff]")


@dataclass
class WordMeta:
    original_word: str
    category: Category
    level: RiskLevel
    is_pinyin: bool = False


class PinyinPreprocessor:
    @staticmethod
    def to_pinyin(text: str) -> str:
        if not text:
            return ""
        chars = list(text)
        pinyin_chars = []
        for ch in chars:
            py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
            if py and py[0]:
                pinyin_chars.append(py[0])
            else:
                if ch in RADICAL_MAP:
                    rad_py = lazy_pinyin(
                        RADICAL_MAP[ch], style=Style.NORMAL, errors="ignore"
                    )
                    if rad_py and rad_py[0]:
                        pinyin_chars.append(rad_py[0])
                    else:
                        pinyin_chars.append(ch)
                else:
                    pinyin_chars.append(ch)
        return "".join(pinyin_chars)

    @staticmethod
    def to_pinyin_initials(text: str) -> str:
        if not text:
            return ""
        py = lazy_pinyin(text, style=Style.FIRST_LETTER, errors="ignore")
        return "".join(p for p in py if p)

    @staticmethod
    def normalize_text(text: str) -> str:
        text = SPLIT_CHAR_PATTERN.sub("", text)
        return text

    @staticmethod
    def try_rejoin_splits(text: str) -> List[Tuple[int, int, str]]:
        rejoined: List[Tuple[int, int, str]] = []
        i = 0
        n = len(text)
        while i < n - 1:
            c1 = text[i]
            c2 = text[i + 1]
            if c1 in RADICAL_MAP or c2 in RADICAL_MAP:
                part1 = RADICAL_MAP.get(c1, c1)
                part2 = RADICAL_MAP.get(c2, c2)
                combined = part1 + part2
                combined_py = PinyinPreprocessor.to_pinyin(combined)
                rejoined.append((i, i + 2, combined_py))
                for span_len in range(3, min(5, n - i + 1)):
                    chars = text[i : i + span_len]
                    parts = [RADICAL_MAP.get(c, c) for c in chars]
                    combined_full = "".join(parts)
                    if len(parts) == span_len:
                        full_py = PinyinPreprocessor.to_pinyin(combined_full)
                        rejoined.append((i, i + span_len, full_py))
            i += 1
        return rejoined


class ACFilter:
    def __init__(self) -> None:
        self._automaton = ahocorasick.Automaton()
        self._word_meta: Dict[str, List[WordMeta]] = {}
        self._pinyin_preprocessor = PinyinPreprocessor()
        self._size = 0
        self._ready = False

    @property
    def size(self) -> int:
        return self._size

    def clear(self) -> None:
        self._automaton = ahocorasick.Automaton()
        self._word_meta.clear()
        self._size = 0
        self._ready = False

    def add_word(
        self,
        word: str,
        category: Category,
        level: RiskLevel = RiskLevel.MEDIUM,
    ) -> None:
        if not word:
            return
        meta = WordMeta(
            original_word=word, category=category, level=level, is_pinyin=False
        )
        self._automaton.add_word(word, (len(word), word))
        self._word_meta.setdefault(word, []).append(meta)
        self._size += 1

        pinyin_form = self._pinyin_preprocessor.to_pinyin(word)
        if pinyin_form and pinyin_form != word:
            py_meta = WordMeta(
                original_word=word,
                category=category,
                level=level,
                is_pinyin=True,
            )
            self._automaton.add_word(pinyin_form, (len(pinyin_form), pinyin_form))
            self._word_meta.setdefault(pinyin_form, []).append(py_meta)

        initials = self._pinyin_preprocessor.to_pinyin_initials(word)
        if initials and len(initials) >= 2 and initials != word:
            init_meta = WordMeta(
                original_word=word,
                category=category,
                level=level,
                is_pinyin=True,
            )
            self._automaton.add_word(initials, (len(initials), initials))
            self._word_meta.setdefault(initials, []).append(init_meta)

    def build(self) -> None:
        if not self._ready:
            self._automaton.make_automaton()
            self._ready = True

    def build_from_list(
        self,
        words: List[Tuple[str, Category, RiskLevel]],
    ) -> int:
        self.clear()
        for word, category, level in words:
            self.add_word(word, category, level)
        self.build()
        return self._size

    def match(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        if not text:
            return hits

        if not self._ready:
            self.build()

        hits.extend(self._match_original(text))
        hits.extend(self._match_pinyin_form(text))
        hits.extend(self._match_split_chars(text))

        return self._deduplicate_and_merge(hits)

    def _match_original(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        for end_idx, (_, matched_word) in self._automaton.iter(text):
            metas = self._word_meta.get(matched_word, [])
            for meta in metas:
                if not meta.is_pinyin:
                    start_pos = end_idx - len(matched_word) + 1
                    hits.append(
                        HitItem(
                            word=meta.original_word,
                            category=meta.category,
                            position=max(0, start_pos),
                            source="ac",
                        )
                    )
        return hits

    def _match_pinyin_form(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        normalized = self._pinyin_preprocessor.normalize_text(text)
        pinyin_text = self._pinyin_preprocessor.to_pinyin(normalized)

        if len(pinyin_text) == 0:
            return hits

        for end_idx, (_, matched_py) in self._automaton.iter(pinyin_text):
            metas = self._word_meta.get(matched_py, [])
            for meta in metas:
                if meta.is_pinyin:
                    approx_pos = self._map_pinyin_pos(
                        text, normalized, pinyin_text, end_idx
                    )
                    hits.append(
                        HitItem(
                            word=f"{meta.original_word}(谐音)",
                            category=meta.category,
                            position=approx_pos,
                            source="ac",
                        )
                    )
        return hits

    def _match_split_chars(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        split_spans = self._pinyin_preprocessor.try_rejoin_splits(text)
        for start, end, combined_py in split_spans:
            if not combined_py:
                continue
            for (
                _end_idx,
                (_, matched_py),
            ) in self._automaton.iter(combined_py):
                metas = self._word_meta.get(matched_py, [])
                for meta in metas:
                    if meta.is_pinyin and len(matched_py) >= 2:
                        hits.append(
                            HitItem(
                                word=f"{meta.original_word}(拆字)",
                                category=meta.category,
                                position=start,
                                source="ac",
                            )
                        )
        return hits

    def _map_pinyin_pos(
        self,
        original: str,
        normalized: str,
        pinyin: str,
        pinyin_end: int,
    ) -> int:
        py_chars = []
        n_chars = 0
        for idx, ch in enumerate(normalized):
            ch_py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
            py_len = len(ch_py[0]) if ch_py and ch_py[0] else 1
            if n_chars + py_len > pinyin_end:
                pos_in_orig = original.find(ch)
                return pos_in_orig if pos_in_orig >= 0 else max(0, idx)
            n_chars += py_len
        return 0

    def _deduplicate_and_merge(self, hits: List[HitItem]) -> List[HitItem]:
        if len(hits) <= 1:
            return hits
        hits.sort(key=lambda h: (h.position, -len(h.word)))
        result: List[HitItem] = []
        for hit in hits:
            is_dup = False
            for existing in result:
                if (
                    existing.position == hit.position
                    and existing.category == hit.category
                    and existing.word == hit.word
                ):
                    is_dup = True
                    break
                span_start = min(existing.position, hit.position)
                span_end = max(
                    existing.position + len(existing.word),
                    hit.position + len(hit.word),
                )
                overlap = (existing.position + len(existing.word) > hit.position) and (
                    hit.position + len(hit.word) > existing.position
                )
                if overlap and existing.category == hit.category:
                    if len(hit.word) > len(existing.word):
                        is_dup = True
                        break
                    else:
                        is_dup = True
                        break
            if not is_dup:
                result.append(hit)
        return result
