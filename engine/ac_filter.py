from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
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
    "白": "白", "瓜": "瓜", "鸟": "鸟", "立": "立",
}

LETTER_HOMOPHONE_MAP: Dict[str, List[str]] = {
    "v": ["微", "威", "喂", "唯"],
    "vx": ["微信"],
    "v信": ["微信"],
    "加v": ["加微"],
    "加vx": ["加微信"],
    "加v信": ["加微信"],
    "q": ["扣", "企"],
    "qq": ["扣扣", "企鹅"],
    "wx": ["微信"],
    "wb": ["微博"],
    "w": ["微"],
    "x": ["信", "洗"],
    "v私聊": ["微私聊"],
    "加v私聊": ["加微私聊"],
}

COMMON_SPLIT_CHARS: Dict[str, str] = {
    "弓虽": "强",
    "女干": "奸",
    "米青": "精",
    "女子": "好",
    "不女": "孬",
    "不子": "孬",
    "日月": "明",
    "林夕": "梦",
    "田力": "男",
    "氵殳": "没",
    "水书": "没",
    "讠兑": "说",
    "言兑": "说",
    "讠青": "请",
    "言青": "请",
    "扌丁": "打",
    "手丁": "打",
    "扌由": "抽",
    "手由": "抽",
    "纟录": "绿",
    "丝录": "绿",
    "纟吉": "结",
    "丝吉": "结",
}

NOISE_CHARS = re.compile(
    r"[\s\u3000\u2000-\u206f\u2e80-\u2eff\u3000-\u303f"
    r"\u4dc0-\u4dff\ufe00-\ufeff\uff00-\uffef"
    r"·~!@#$%^&*()\-_+=\[\]{}|\\;:'\",.<>?/`！￥……（）——【】、；‘’，。、《》？`]+"
)

CJK_RANGE = (0x4E00, 0x9FFF)


@dataclass
class WordMeta:
    original_word: str
    category: Category
    level: RiskLevel
    is_pinyin: bool = False
    is_initials: bool = False


@dataclass
class MatchCandidate:
    start: int
    end: int
    matched_form: str
    meta: WordMeta
    match_type: str
    length_in_original: int


@dataclass
class NormalizedSegment:
    text: str
    start_map: List[int]
    end_map: List[int]


class TextNormalizer:
    @staticmethod
    def normalize_full(text: str) -> NormalizedSegment:
        if not text:
            return NormalizedSegment(text="", start_map=[], end_map=[])

        normalized_chars: List[str] = []
        start_map: List[int] = []
        end_map: List[int] = []

        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            skip = NOISE_CHARS.match(ch)
            if skip:
                i += 1
                continue
            mapped = RADICAL_MAP.get(ch)
            if mapped:
                for j, mc in enumerate(mapped):
                    normalized_chars.append(mc)
                    start_map.append(i)
                    end_map.append(i + 1)
                i += 1
                continue
            if ch.isascii() and ch.isalpha():
                normalized_chars.append(ch.lower())
                start_map.append(i)
                end_map.append(i + 1)
                i += 1
                continue
            if ord(ch) < 128:
                i += 1
                continue
            normalized_chars.append(ch)
            start_map.append(i)
            end_map.append(i + 1)
            i += 1

        return NormalizedSegment(
            text="".join(normalized_chars),
            start_map=start_map,
            end_map=end_map,
        )

    @staticmethod
    def expand_letter_homophones(text: str) -> List[Tuple[str, int, int]]:
        results: List[Tuple[str, int, int]] = []
        lower = text.lower()
        for pattern, replacements in LETTER_HOMOPHONE_MAP.items():
            idx = 0
            while True:
                pos = lower.find(pattern, idx)
                if pos < 0:
                    break
                for repl in replacements:
                    expanded = lower[:pos] + repl + lower[pos + len(pattern):]
                    results.append((expanded, pos, len(repl)))
                idx = pos + 1
        return results

    @staticmethod
    def to_pinyin(text: str) -> str:
        if not text:
            return ""
        result = []
        for ch in text:
            py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
            if py and py[0]:
                result.append(py[0])
            else:
                mapped = RADICAL_MAP.get(ch)
                if mapped:
                    py_m = lazy_pinyin(
                        mapped, style=Style.NORMAL, errors="ignore"
                    )
                    if py_m and py_m[0]:
                        result.append(py_m[0])
                    else:
                        result.append(ch)
                else:
                    result.append(ch)
        return "".join(result)

    @staticmethod
    def to_pinyin_initials(text: str) -> str:
        if not text:
            return ""
        py = lazy_pinyin(text, style=Style.FIRST_LETTER, errors="ignore")
        return "".join(p for p in py if p)


class PinyinPositionMapper:
    def __init__(self, original: str, normalized: NormalizedSegment) -> None:
        self._original = original
        self._norm = normalized
        self._py_offsets: List[int] = []
        self._compute_pinyin_offsets()

    def _compute_pinyin_offsets(self) -> None:
        offsets = [0]
        for ch in self._norm.text:
            py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
            py_len = len(py[0]) if py and py[0] else 1
            offsets.append(offsets[-1] + py_len)
        self._py_offsets = offsets

    def map_pinyin_pos(self, py_pos: int, py_length: int) -> Tuple[int, int]:
        norm_start = 0
        norm_end = len(self._norm.text)
        for i in range(len(self._py_offsets) - 1):
            if self._py_offsets[i] <= py_pos < self._py_offsets[i + 1]:
                norm_start = i
                break
        for i in range(norm_start, len(self._py_offsets) - 1):
            if self._py_offsets[i] < py_pos + py_length <= self._py_offsets[i + 1]:
                norm_end = i + 1
                break
            elif self._py_offsets[i + 1] >= py_pos + py_length:
                norm_end = i + 1
                break

        if norm_start >= len(self._norm.start_map):
            norm_start = len(self._norm.start_map) - 1
        if norm_end > len(self._norm.end_map):
            norm_end = len(self._norm.end_map)

        orig_start = self._norm.start_map[max(0, min(norm_start, len(self._norm.start_map) - 1))]
        orig_end = self._norm.end_map[max(0, min(norm_end - 1, len(self._norm.end_map) - 1))]
        return orig_start, orig_end - orig_start


class SplitCharCombiner:
    MAX_SPAN = 6

    @staticmethod
    def try_combine(
        text: str, norm: NormalizedSegment
    ) -> List[Tuple[int, int, str, str]]:
        results: List[Tuple[int, int, str, str]] = []
        n = len(norm.text)
        if n < 2:
            return results

        for start in range(n):
            for span_len in range(2, min(SplitCharCombiner.MAX_SPAN, n - start + 1)):
                end = start + span_len
                norm_segment = norm.text[start:end]

                combined_forms: List[str] = []

                common_combined = SplitCharCombiner._try_common_splits(norm_segment)
                if common_combined:
                    combined_forms.append(common_combined)

                radical_combined = SplitCharCombiner._combine_radicals(norm_segment)
                if radical_combined and radical_combined != norm_segment:
                    combined_forms.append(radical_combined)

                if len(norm_segment) >= 4:
                    multi_combined = SplitCharCombiner._combine_multiple_splits(norm_segment)
                    if multi_combined and multi_combined != norm_segment:
                        combined_forms.append(multi_combined)

                orig_start = norm.start_map[start]
                orig_end = norm.end_map[end - 1]
                orig_text = text[orig_start:orig_end]

                for combined in combined_forms:
                    if combined and combined != norm_segment:
                        results.append((orig_start, orig_end, combined, orig_text))
                        combined_py = TextNormalizer.to_pinyin(combined)
                        if combined_py != combined:
                            results.append((orig_start, orig_end, combined_py, orig_text))

        return results

    @staticmethod
    def _try_common_splits(segment: str) -> Optional[str]:
        if segment in COMMON_SPLIT_CHARS:
            return COMMON_SPLIT_CHARS[segment]

        if len(segment) == 4:
            first_two = segment[:2]
            last_two = segment[2:]
            if first_two in COMMON_SPLIT_CHARS and last_two in COMMON_SPLIT_CHARS:
                return COMMON_SPLIT_CHARS[first_two] + COMMON_SPLIT_CHARS[last_two]

        return None

    @staticmethod
    def _combine_multiple_splits(segment: str) -> str:
        result = []
        i = 0
        n = len(segment)
        while i < n:
            if i + 1 < n:
                two_chars = segment[i:i + 2]
                if two_chars in COMMON_SPLIT_CHARS:
                    result.append(COMMON_SPLIT_CHARS[two_chars])
                    i += 2
                    continue
            ch = segment[i]
            if ch in RADICAL_MAP and i + 1 < n:
                next_ch = segment[i + 1]
                combined = RADICAL_MAP[ch] + next_ch
                result.append(combined)
                i += 2
                continue
            result.append(ch)
            i += 1
        return "".join(result)

    @staticmethod
    def _combine_radicals(segment: str) -> str:
        chars = []
        i = 0
        n = len(segment)
        while i < n:
            ch = segment[i]
            if ch in RADICAL_MAP and i + 1 < n:
                next_ch = segment[i + 1]
                combined = RADICAL_MAP[ch] + next_ch
                chars.append(combined)
                i += 2
                continue
            chars.append(ch)
            i += 1
        return "".join(chars)


class ACFilter:
    def __init__(self) -> None:
        self._automaton = ahocorasick.Automaton()
        self._word_meta: Dict[str, List[WordMeta]] = {}
        self._normalizer = TextNormalizer()
        self._combiner = SplitCharCombiner()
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

        normalized = self._normalizer.normalize_full(word).text
        if not normalized:
            normalized = word

        self._add_pattern(
            normalized,
            WordMeta(
                original_word=word,
                category=category,
                level=level,
                is_pinyin=False,
                is_initials=False,
            ),
        )

        pinyin_form = self._normalizer.to_pinyin(normalized)
        if pinyin_form and pinyin_form != normalized and len(pinyin_form) >= 2:
            self._add_pattern(
                pinyin_form,
                WordMeta(
                    original_word=word,
                    category=category,
                    level=level,
                    is_pinyin=True,
                    is_initials=False,
                ),
            )

        initials = self._normalizer.to_pinyin_initials(normalized)
        if initials and len(initials) >= 2 and initials != normalized:
            self._add_pattern(
                initials,
                WordMeta(
                    original_word=word,
                    category=category,
                    level=level,
                    is_pinyin=True,
                    is_initials=True,
                ),
            )

    def _add_pattern(self, pattern: str, meta: WordMeta) -> None:
        if not pattern:
            return
        self._automaton.add_word(pattern, (len(pattern), pattern))
        self._word_meta.setdefault(pattern, []).append(meta)
        self._size += 1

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

        norm = self._normalizer.normalize_full(text)
        mapper = PinyinPositionMapper(text, norm)

        hits.extend(self._match_original(text))
        hits.extend(self._match_normalized(text, norm, mapper))
        hits.extend(self._match_pinyin(text, norm, mapper))
        hits.extend(self._match_letter_homophones(text, norm, mapper))
        hits.extend(self._match_split_chars(text, norm))

        return self._deduplicate_and_merge(hits, text)

    def _match_original(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        for end_idx, (match_len, matched_word) in self._automaton.iter(text):
            metas = self._word_meta.get(matched_word, [])
            for meta in metas:
                if not meta.is_pinyin and not meta.is_initials:
                    start_pos = end_idx - match_len + 1
                    orig_text = text[start_pos : start_pos + match_len]
                    hits.append(
                        HitItem(
                            word=orig_text,
                            canonical_word=meta.original_word,
                            category=meta.category,
                            position=start_pos,
                            length=match_len,
                            source="ac",
                            match_type="exact",
                        )
                    )
        return hits

    def _match_normalized(
        self,
        original: str,
        norm: NormalizedSegment,
        mapper: PinyinPositionMapper,
    ) -> List[HitItem]:
        hits: List[HitItem] = []
        if not norm.text:
            return hits

        for end_idx, (match_len, matched_word) in self._automaton.iter(norm.text):
            metas = self._word_meta.get(matched_word, [])
            for meta in metas:
                if not meta.is_pinyin and not meta.is_initials:
                    norm_start = end_idx - match_len + 1
                    if norm_start < 0 or norm_start + match_len > len(norm.start_map):
                        continue
                    orig_start = norm.start_map[norm_start]
                    orig_end = norm.end_map[norm_start + match_len - 1]
                    orig_length = orig_end - orig_start
                    orig_text = original[orig_start:orig_end]
                    if orig_text == meta.original_word:
                        continue
                    hits.append(
                        HitItem(
                            word=orig_text,
                            canonical_word=meta.original_word,
                            category=meta.category,
                            position=orig_start,
                            length=orig_length,
                            source="ac",
                            match_type="exact",
                        )
                    )
        return hits

    def _match_pinyin(
        self,
        original: str,
        norm: NormalizedSegment,
        mapper: PinyinPositionMapper,
    ) -> List[HitItem]:
        hits: List[HitItem] = []
        pinyin_text = self._normalizer.to_pinyin(norm.text)
        if not pinyin_text:
            return hits

        for end_idx, (match_len, matched_py) in self._automaton.iter(pinyin_text):
            metas = self._word_meta.get(matched_py, [])
            for meta in metas:
                if meta.is_pinyin:
                    py_start = end_idx - match_len + 1
                    orig_start, orig_length = mapper.map_pinyin_pos(
                        py_start, match_len
                    )
                    orig_end = orig_start + orig_length
                    if orig_end > len(original):
                        orig_end = len(original)
                        orig_length = orig_end - orig_start
                    orig_text = original[orig_start:orig_end]
                    match_type = "initials" if meta.is_initials else "homophonic"
                    hits.append(
                        HitItem(
                            word=orig_text,
                            canonical_word=meta.original_word,
                            category=meta.category,
                            position=orig_start,
                            length=orig_length,
                            source="ac",
                            match_type=match_type,
                        )
                    )
        return hits

    def _match_letter_homophones(
        self,
        original: str,
        norm: NormalizedSegment,
        mapper: PinyinPositionMapper,
    ) -> List[HitItem]:
        hits: List[HitItem] = []
        expansions = self._normalizer.expand_letter_homophones(original)
        for expanded, pos, repl_len in expansions:
            for end_idx, (match_len, matched) in self._automaton.iter(expanded):
                metas = self._word_meta.get(matched, [])
                for meta in metas:
                    start_in_expanded = end_idx - match_len + 1
                    if start_in_expanded <= pos < start_in_expanded + match_len:
                        orig_len = max(1, repl_len)
                        hits.append(
                            HitItem(
                                word=original[pos : pos + orig_len],
                                canonical_word=meta.original_word,
                                category=meta.category,
                                position=pos,
                                length=orig_len,
                                source="ac",
                                match_type="homophonic",
                            )
                        )
        return hits

    def _match_split_chars(
        self,
        original: str,
        norm: NormalizedSegment,
    ) -> List[HitItem]:
        hits: List[HitItem] = []
        combined_segments = self._combiner.try_combine(original, norm)
        for orig_start, orig_end, combined_form, orig_text in combined_segments:
            if not combined_form:
                continue
            for (
                end_idx,
                (match_len, matched),
            ) in self._automaton.iter(combined_form):
                metas = self._word_meta.get(matched, [])
                for meta in metas:
                    if match_len <= len(combined_form):
                        hits.append(
                            HitItem(
                                word=orig_text,
                                canonical_word=meta.original_word,
                                category=meta.category,
                                position=orig_start,
                                length=orig_end - orig_start,
                                source="ac",
                                match_type="split",
                            )
                        )
        return hits

    def _deduplicate_and_merge(
        self, hits: List[HitItem], original: str
    ) -> List[HitItem]:
        if len(hits) <= 1:
            return hits

        hits.sort(key=lambda h: (h.position, -h.length, _match_priority(h.match_type)))

        result: List[HitItem] = []
        covered_end = -1
        seen_keys = set()

        for hit in hits:
            key = (hit.position, hit.length, hit.canonical_word, hit.category)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            if hit.position >= covered_end:
                result.append(hit)
                covered_end = hit.position + hit.length
            else:
                overlap = hit.position < covered_end and (
                    hit.position + hit.length
                ) > max(hit.position, covered_end)
                if not overlap:
                    result.append(hit)
                    covered_end = max(covered_end, hit.position + hit.length)
                else:
                    has_same_canonical = any(
                        h.canonical_word == hit.canonical_word
                        and h.category == hit.category
                        for h in result
                    )
                    if not has_same_canonical and _match_priority(hit.match_type) < 3:
                        result.append(hit)
                        covered_end = max(covered_end, hit.position + hit.length)

        return result


def _match_priority(match_type: Optional[str]) -> int:
    return {
        "exact": 0,
        "split": 1,
        "homophonic": 2,
        "initials": 3,
        "semantic": 4,
        None: 99,
    }.get(match_type or "", 99)
