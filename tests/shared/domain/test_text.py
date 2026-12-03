from collections import Counter

from policy_rag.shared.domain.text import bigram_coverage, bigrams, normalize


def test_normalize_removes_spaces_and_punctuation():
    assert normalize("제 3 조(보험금의 지급)") == "제3조보험금의지급"


def test_normalize_applies_nfkc():
    assert normalize("Ⅱ") == "II"
    assert normalize("①항") == "1항"


def test_normalize_removes_newlines_and_middle_dots():
    assert normalize("가·나\n다,\t라.") == "가나다라"


def test_bigrams_count_duplicates_on_normalized_text():
    assert bigrams("아 아아") == Counter({"아아": 2})


def test_bigrams_of_single_char_is_empty():
    assert bigrams("가.") == Counter()


def test_bigram_coverage_full_containment():
    assert bigram_coverage("가나다라", "나다라") == 1.0


def test_bigram_coverage_partial():
    assert bigram_coverage("가나", "가나다") == 0.5


def test_bigram_coverage_counts_duplicates():
    assert bigram_coverage("아아", "아아아") == 0.5


def test_bigram_coverage_of_empty_target_is_zero():
    assert bigram_coverage("가나다", "...") == 0.0
