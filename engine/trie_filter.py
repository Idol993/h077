from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from models.schemas import Category, HitItem, RiskLevel


@dataclass
class TrieNode:
    children: Dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    word: Optional[str] = None
    category: Optional[Category] = None
    level: Optional[RiskLevel] = None


class TrieFilter:
    def __init__(self) -> None:
        self._root: TrieNode = TrieNode()
        self._size: int = 0

    @property
    def size(self) -> int:
        return self._size

    def clear(self) -> None:
        self._root = TrieNode()
        self._size = 0

    def add_word(
        self,
        word: str,
        category: Category,
        level: RiskLevel = RiskLevel.MEDIUM,
    ) -> bool:
        if not word:
            return False
        node = self._root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        if node.is_end and node.word == word:
            return False
        node.is_end = True
        node.word = word
        node.category = category
        node.level = level
        self._size += 1
        return True

    def build_from_list(
        self,
        words: List[Tuple[str, Category, RiskLevel]],
    ) -> int:
        self.clear()
        count = 0
        for word, category, level in words:
            if self.add_word(word, category, level):
                count += 1
        return count

    def match(self, text: str) -> List[HitItem]:
        hits: List[HitItem] = []
        if not text:
            return hits

        n = len(text)
        i = 0
        while i < n:
            node = self._root
            longest_end: Optional[TrieNode] = None
            longest_len = 0
            j = i
            while j < n and text[j] in node.children:
                node = node.children[text[j]]
                j += 1
                if node.is_end:
                    longest_end = node
                    longest_len = j - i
            if longest_end is not None and longest_end.word is not None:
                hits.append(
                    HitItem(
                        word=longest_end.word,
                        category=longest_end.category,
                        position=i,
                        source="trie",
                    )
                )
                i += longest_len
            else:
                i += 1

        return self._deduplicate(hits)

    def _deduplicate(self, hits: List[HitItem]) -> List[HitItem]:
        if len(hits) <= 1:
            return hits
        hits.sort(key=lambda h: (h.position, -len(h.word)))
        result: List[HitItem] = []
        covered_end = -1
        for hit in hits:
            if hit.position >= covered_end:
                result.append(hit)
                covered_end = hit.position + len(hit.word)
            else:
                existing = result[-1]
                if hit.position == existing.position and len(hit.word) > len(
                    existing.word
                ):
                    result[-1] = hit
                    covered_end = hit.position + len(hit.word)
        return result
