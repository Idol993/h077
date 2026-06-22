import sys
sys.path.insert(0, '.')

from engine.ac_filter import ACFilter
from models.schemas import Category, RiskLevel


def test_split_chars():
    print("=" * 60)
    print("测试1: 拆字识别")
    print("=" * 60)

    ac = ACFilter()
    test_words = [
        ("强奸", Category.PORNOGRAPHY, RiskLevel.HIGH),
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("微信", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("加微信", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("毒品", Category.PORNOGRAPHY, RiskLevel.HIGH),
        ("没", Category.INSULT, RiskLevel.MEDIUM),
    ]
    ac.build_from_list(test_words)

    test_cases = [
        ("氵殳", "没"),
        ("弓虽女干", "强奸"),
        ("法 轮 功", "法轮功"),
        ("法·轮·功", "法轮功"),
        ("加v信", "加微信"),
        ("VX联系", "微信"),
        ("vx联系我", "微信"),
        ("加V私聊", "微信"),
    ]

    for text, expected_word in test_cases:
        hits = ac.match(text)
        print(f"\n输入: {repr(text)}")
        print(f"预期命中: {expected_word}")
        if hits:
            for h in hits:
                print(f"  [OK] 命中: 原文={repr(h.word)}, 规范词={h.canonical_word}, "
                      f"位置={h.position}, 长度={h.length}, "
                      f"类型={h.match_type}, 分类={h.category.value}")
        else:
            print(f"  [FAIL] 未命中")


def test_normalization():
    print("\n" + "=" * 60)
    print("测试2: 噪声字符归一化")
    print("=" * 60)

    ac = ACFilter()
    ac.build_from_list([
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("共产党", Category.POLITICS, RiskLevel.BLOCK),
    ])

    test_cases = [
        "法 轮 功",
        "法·轮·功",
        "法,轮,功",
        "法_轮_功",
        "法/轮/功",
        "法\\轮\\功",
        "法　轮　功",
        "法\t轮\t功",
        "法\n轮\n功",
        " 法 轮 功 ",
    ]

    for text in test_cases:
        hits = ac.match(text)
        print(f"\n输入: {repr(text)}")
        if hits:
            for h in hits:
                print(f"  [OK] 命中: 原文={repr(h.word)}, 规范词={h.canonical_word}, "
                      f"位置={h.position}, 长度={h.length}")
        else:
            print(f"  [FAIL] 未命中")


def test_homophonic():
    print("\n" + "=" * 60)
    print("测试3: 谐音识别")
    print("=" * 60)

    ac = ACFilter()
    ac.build_from_list([
        ("微信", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("扣扣", Category.ADVERTISING, RiskLevel.MEDIUM),
        ("淘宝", Category.ADVERTISING, RiskLevel.MEDIUM),
    ])

    test_cases = [
        ("vx", "微信"),
        ("VX", "微信"),
        ("v信", "微信"),
        ("V信", "微信"),
        ("wx", "微信"),
        ("扣扣", "扣扣"),
        ("QQ", "扣扣"),
        ("taobao", "淘宝"),
    ]

    for text, expected in test_cases:
        hits = ac.match(text)
        print(f"\n输入: {repr(text)} -> 期望: {expected}")
        if hits:
            for h in hits:
                print(f"  [OK] 命中: 原文={repr(h.word)}, 规范词={h.canonical_word}, "
                      f"类型={h.match_type}")
        else:
            print(f"  [FAIL] 未命中")


def test_position_mapping():
    print("\n" + "=" * 60)
    print("测试4: 原文位置映射准确性")
    print("=" * 60)

    ac = ACFilter()
    ac.build_from_list([
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("强奸", Category.PORNOGRAPHY, RiskLevel.HIGH),
    ])

    test_cases = [
        ("这是法 轮 功的内容", "法 轮 功", 2, 5),
        ("检测到弓虽女干内容", "弓虽女干", 4, 4),
        ("开头法·轮·功结尾", "法·轮·功", 2, 5),
    ]

    for text, expected_span, expected_pos, expected_len in test_cases:
        hits = ac.match(text)
        print(f"\n输入: {repr(text)}")
        print(f"期望片段: {repr(expected_span)}, 位置={expected_pos}, 长度={expected_len}")
        if hits:
            for h in hits:
                actual_span = text[h.position:h.position + h.length]
                correct = (h.position == expected_pos and
                          h.length == expected_len and
                          actual_span == expected_span)
                status = "[OK]" if correct else "[FAIL]"
                print(f"  {status} 原文片段={repr(actual_span)}, "
                      f"位置={h.position}, 长度={h.length}")
        else:
            print(f"  [FAIL] 未命中")


def test_priority_deduplication():
    print("\n" + "=" * 60)
    print("测试5: 匹配优先级与去重")
    print("=" * 60)

    ac = ACFilter()
    ac.build_from_list([
        ("法轮功", Category.POLITICS, RiskLevel.BLOCK),
        ("轮", Category.PORNOGRAPHY, RiskLevel.MEDIUM),
        ("法轮", Category.VIOLENCE, RiskLevel.HIGH),
    ])

    text = "这是法轮功的内容"
    hits = ac.match(text)
    print(f"\n输入: {repr(text)}")
    print("词表包含: 法轮功(政治), 法轮(暴力), 轮(色情)")
    print("期望: 优先命中最长匹配'法轮功'(精确匹配)")
    if hits:
        for h in hits:
            print(f"  [OK] 命中: {repr(h.word)} -> {h.canonical_word}, "
                  f"类型={h.match_type}, 分类={h.category.value}")
    else:
        print(f"  [FAIL] 未命中")


if __name__ == "__main__":
    test_split_chars()
    test_normalization()
    test_homophonic()
    test_position_mapping()
    test_priority_deduplication()
    print("\n" + "=" * 60)
    print("所有测试完成")
    print("=" * 60)
