import sys
sys.path.insert(0, '.')

from models.schemas import Category, RiskLevel, HitItem
from engine.trie_filter import TrieFilter
from engine.ac_filter import ACFilter


def test_trie_filter():
    print("=" * 60)
    print("测试 Trie 过滤器")
    print("=" * 60)

    trie = TrieFilter()
    words = [
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("毒品", Category.PORNOGRAPHY, RiskLevel.HIGH),
        ("微信", Category.ADVERTISING, RiskLevel.MEDIUM),
    ]
    trie.build_from_list(words)

    test_cases = [
        ("这里有法轮功的内容", "法轮功"),
        ("毒品是有害的", "毒品"),
        ("加微信好友", "微信"),
    ]

    for text, expected in test_cases:
        hits = trie.match(text)
        found = any(h.canonical_word == expected for h in hits)
        status = "[OK]" if found else "[FAIL]"
        print(f"{status} 输入: {repr(text)} -> 期望: {expected}")
        for h in hits:
            print(f"     命中: {h.word} -> {h.canonical_word}, "
                  f"位置={h.position}, 长度={h.length}, 类型={h.match_type}")


def test_ac_filter_enhanced():
    print("\n" + "=" * 60)
    print("测试 AC 过滤器（增强版）")
    print("=" * 60)

    ac = ACFilter()
    words = [
        ("强奸", Category.PORNOGRAPHY, RiskLevel.HIGH),
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("微信", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("加微信", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("没", Category.INSULT, RiskLevel.MEDIUM),
    ]
    ac.build_from_list(words)

    bypass_cases = [
        ("氵殳", "没", "拆字"),
        ("弓虽女干", "强奸", "拆字"),
        ("法 轮 功", "法轮功", "空格"),
        ("法·轮·功", "法轮功", "符号"),
        ("加v信", "加微信", "谐音"),
        ("VX联系", "微信", "谐音"),
    ]

    print("\n绕过识别测试:")
    for text, expected, bypass_type in bypass_cases:
        hits = ac.match(text)
        found = any(h.canonical_word == expected for h in hits)
        status = "[OK]" if found else "[FAIL]"
        print(f"{status} [{bypass_type}] {repr(text)} -> {expected}")
        if hits:
            for h in hits:
                print(f"     原文={repr(h.word)}, 规范词={h.canonical_word}, "
                      f"位置={h.position}, 长度={h.length}, 类型={h.match_type}")


def test_hit_item_schema():
    print("\n" + "=" * 60)
    print("测试 HitItem 数据模型")
    print("=" * 60)

    hit = HitItem(
        word="氵殳",
        canonical_word="没",
        category=Category.INSULT,
        position=0,
        length=2,
        source="ac",
        match_type="split",
    )
    print("[OK] HitItem 创建成功")
    print(f"     word: {hit.word}")
    print(f"     canonical_word: {hit.canonical_word}")
    print(f"     category: {hit.category.value}")
    print(f"     position: {hit.position}")
    print(f"     length: {hit.length}")
    print(f"     source: {hit.source}")
    print(f"     match_type: {hit.match_type}")

    hit_dict = hit.model_dump()
    assert hit_dict["canonical_word"] == "没"
    assert hit_dict["match_type"] == "split"
    print("[OK] HitItem 序列化成功")


def test_risk_level_calculation():
    print("\n" + "=" * 60)
    print("测试双阈值风险计算")
    print("=" * 60)

    from routers.moderate import _compute_risk

    test_cases = [
        ("高阈值语义命中政治", [
            HitItem(word="测试", canonical_word="法轮功",
                    category=Category.POLITICS, position=0, length=2,
                    source="semantic", match_type="semantic", similarity=0.95)
        ], RiskLevel.BLOCK),
        ("低阈值语义命中政治", [
            HitItem(word="测试", canonical_word="敏感词",
                    category=Category.POLITICS, position=0, length=2,
                    source="semantic", match_type="semantic", similarity=0.85)
        ], RiskLevel.MEDIUM),
        ("精确命中政治", [
            HitItem(word="法轮功", canonical_word="法轮功",
                    category=Category.POLITICS, position=0, length=3,
                    source="ac", match_type="exact")
        ], RiskLevel.BLOCK),
        ("精确命中色情", [
            HitItem(word="强奸", canonical_word="强奸",
                    category=Category.PORNOGRAPHY, position=0, length=2,
                    source="ac", match_type="split")
        ], RiskLevel.BLOCK),
        ("精确命中广告", [
            HitItem(word="VX", canonical_word="微信",
                    category=Category.ADVERTISING, position=0, length=2,
                    source="ac", match_type="homophonic")
        ], RiskLevel.MEDIUM),
    ]

    for desc, hits, expected in test_cases:
        result = _compute_risk(hits)
        status = "[OK]" if result == expected else "[FAIL]"
        print(f"{status} {desc}: 期望={expected.value}, 实际={result.value}")


def test_match_deduplication():
    print("\n" + "=" * 60)
    print("测试匹配去重逻辑")
    print("=" * 60)

    from routers.moderate import _merge_hits

    hits = [
        HitItem(word="法轮功", canonical_word="法轮功",
                category=Category.POLITICS, position=2, length=3,
                source="trie", match_type="exact"),
        HitItem(word="法轮", canonical_word="法轮",
                category=Category.VIOLENCE, position=2, length=2,
                source="ac", match_type="exact"),
        HitItem(word="轮", canonical_word="轮",
                category=Category.PORNOGRAPHY, position=3, length=1,
                source="ac", match_type="exact"),
    ]

    merged = _merge_hits(hits)
    print(f"[OK] 合并前: {len(hits)} 条, 合并后: {len(merged)} 条")
    for h in merged:
        print(f"     {h.word} -> {h.canonical_word}, 位置={h.position}, "
              f"长度={h.length}, 类型={h.match_type}")


if __name__ == "__main__":
    test_trie_filter()
    test_ac_filter_enhanced()
    test_hit_item_schema()
    test_risk_level_calculation()
    test_match_deduplication()
    print("\n" + "=" * 60)
    print("所有集成测试完成")
    print("=" * 60)
