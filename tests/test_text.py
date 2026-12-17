from datetime import date

from conftest import RULING, to_rtf

from courtcls.data import text


def test_rtf_to_text_decodes_cp1251_and_drops_markup():
    raw = to_rtf("Позовна заява\x00 про  визнання")
    assert text.rtf_to_text(raw) == "Позовна заява про визнання"


def test_claim_section_is_between_the_two_headings():
    claim = text.claim_section(RULING)
    assert claim.startswith("До суду 01.06.2021 надійшла")
    assert claim.endswith("категорія справи 112030200")
    assert "Відкрити провадження" not in claim and "Петренко" not in claim
    # Headings are often typed with spaces between the letters
    assert text.claim_section("Суд в с т а н о в и в : позов подано. П О С Т А Н О В И В: ні") \
        == "позов подано"
    assert text.claim_section("Текст без жодного заголовка") == ""


def test_mask_removes_category_judge_and_case_number():
    masked = text.mask(RULING)
    assert "112030200" not in masked and "[CATEGORY]" in masked
    assert "Петренко" not in masked and "суддя [JUDGE]" in masked
    assert "320/1234/21" not in masked and "[CASE]" in masked
    # A date keeps its digits: only the case-number pattern is masked
    assert "01.06.2021" in masked
    assert not text.CATEGORY_LEAK.search(masked)


def test_defendant_type():
    cases = {
        "ОСОБА_1 до Головного управління Пенсійного фонду України про перерахунок": "pension_fund",
        "ОСОБА_1 до військової частини А0000 про стягнення": "military",
        "ОСОБА_1 до Київської міської ради про скасування рішення": "local_council",
        # The specific agency wins over the generic "рада" that follows it
        "ОСОБА_1 до управління соціального захисту населення міської ради про виплату":
            "social_protection",
        # An agency suing a private party is found in the opening, not in the defendant
        "Головне управління ДПС у Львівській області до ОСОБА_1 про стягнення боргу": "tax",
        "ОСОБА_1 до ОСОБА_2 про визнання дій протиправними": "other",
        "": "other",
    }
    assert {claim: text.defendant_type(claim) for claim in cases} == cases


def test_filing_date_takes_the_date_next_to_a_filing_verb():
    ruled = date(2021, 6, 15)
    assert text.filing_date("До суду 01.06.2021 надійшла позовна заява", ruled) == date(2021, 6, 1)
    assert text.filing_date("Позов подано 3 червня 2021 року", ruled) == date(2021, 6, 3)
    # The latest of several candidates
    assert text.filing_date("Позов подано 01.06.2021, уточнення подано 07.06.2021", ruled) \
        == date(2021, 6, 7)


def test_filing_date_rejects_impossible_candidates():
    ruled = date(2021, 6, 15)
    assert text.filing_date("Договір укладено 01.06.2021 між сторонами", ruled) is None
    assert text.filing_date("Позов надійшов 20.06.2021", ruled) is None       # after the ruling
    assert text.filing_date("Позов надійшов 01.06.2019", ruled) is None       # over a year before
    assert text.filing_date("Позов надійшов 31.02.2021", ruled) is None       # not a date
    assert text.filing_date("УХВАЛИВ: скаргу подати до 10.06.2021", ruled) is None  # operative part


def test_v2_ends_the_claim_only_at_an_operative_heading_with_a_colon():
    inline = ("Суд встановив: позов про скасування постанови в справі про правопорушення. "
              "УХВАЛИВ: відкрити провадження")
    assert text.claim_section(inline, "v1") == "позов про скасування"       # the v1 fault
    assert text.claim_section(inline, "v2") == \
        "позов про скасування постанови в справі про правопорушення"
    panel = "Колегія суддів ВСТАНОВИЛА: позов подано. У Х В А Л И Л А : відкрити провадження"
    assert "відкрити" in text.claim_section(panel, "v1")                   # no end found in v1
    assert text.claim_section(panel, "v2") == "позов подано"
    # Without any heading followed by a colon, v2 falls back to the v1 rule
    assert text.claim_section("встановив: позов. УХВАЛИВ відкрити", "v2") == "позов"


def test_v2_masks_case_numbers_with_a_four_digit_year():
    claim = "у справі № 640/12345/2021 та № 320/1234/21; код 00/24/2406"
    assert text.mask(claim, "v1") == "у справі № 640/12345/2021 та № [CASE]; код 00/24/2406"
    assert text.mask(claim, "v2") == "у справі № [CASE] та № [CASE]; код 00/24/2406"


def test_v2_skips_the_ruling_s_own_date_in_its_header():
    ruled = date(2021, 1, 4)
    ruling = ("УХВАЛА 04 січня 2021 року справа № 580/38/21 Суддя перевірив позов, поданий "
              "Головним управлінням ДПС, встановив: позов подано 28.12.2020 до суду")
    assert text.filing_date(ruling, ruled, "v1") == ruled                   # the v1 fault
    assert text.filing_date(ruling, ruled, "v2") == date(2020, 12, 28)
    # The same date in the body is a real same-day filing and is kept
    body = "УХВАЛА 04 січня 2021 року встановив: позов надійшов до суду 04.01.2021"
    assert text.filing_date(body, ruled, "v2") == ruled


def test_an_unknown_feature_version_is_refused():
    import pytest

    with pytest.raises(ValueError, match="unknown feature version"):
        text.mask("x", "v9")
