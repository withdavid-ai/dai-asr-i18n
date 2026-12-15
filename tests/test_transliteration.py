"""The transliteration maps: their fingerprint, file format, lookup and folding."""

from __future__ import annotations

import csv

import pytest

from dai_asr_i18n.normalization import normalize_pair
from dai_asr_i18n.normalization import transliteration_maps as maps
from dai_asr_i18n.normalization.tokens import tokenize
from dai_asr_i18n.normalization.transliteration import tokenization


def test_committed_maps_match_their_fingerprint():
    assert maps.maps_digest() == maps.MAPS_SHA256
    assert sorted(path.stem for path in maps.MAPS_DIR.glob("*.tsv")) == sorted(maps.LANGUAGES)


@pytest.mark.parametrize("language", sorted(maps.LANGUAGES))
def test_map_files_hold_only_the_columns_scoring_reads(language):
    with maps.map_path(language).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)
    assert reader.fieldnames == ["native", "target", "decision", "occurrences", "preferred"]
    assert {row["decision"] for row in rows} <= {"map", "native_block", "preferred"}
    assert {row["preferred"] for row in rows} <= {"yes", "no"}
    assert all(row["preferred"] == "yes" for row in rows if row["decision"] == "preferred")
    assert all(row["occurrences"].isdigit() for row in rows if row["decision"] == "map")
    assert maps.load_map(language).exact


def test_preferred_rows_do_not_change_lookup():
    loaded = maps.load_map("hi")
    assert "यूट्यूब" in maps.preferred_spellings("hi")
    preferred_only = {
        row["native"]
        for row in csv.DictReader(maps.map_path("hi").open(encoding="utf-8", newline=""), delimiter="\t")
        if row["decision"] == "preferred"
    }
    mapped, _ = maps.read_map_file(maps.map_path("hi"))
    assert all(row["decision"] == "map" for row in mapped)
    assert {native for native in preferred_only if native in loaded.exact} <= {row["native"] for row in mapped}


@pytest.mark.parametrize(
    "language,left,right",
    [
        ("hi", "कम्प्यूटर", "कंप्यूटर"),
        ("hi", "फ़ोन", "फोन"),
        ("ar", "إيميل", "ايميل"),
        ("ru", "ёлка", "елка"),
        ("ja", "コンピュータ", "コンピューター"),
    ],
)
def test_spelling_variants_share_a_key(language, left, right):
    assert maps.variant_key(language, left) == maps.variant_key(language, right)


def test_a_class_folds_native_spellings_and_its_latin_form_to_one_representative():
    computer = maps.fold("hi", "computer")
    assert computer != "computer"
    assert maps.fold("hi", "कंप्यूटर") == computer
    assert maps.fold("hi", "कम्प्यूटर") == computer


def test_text_that_matches_no_class_is_unchanged():
    assert maps.fold("hi", "नमस्ते दोस्त") == "नमस्ते दोस्त"
    assert maps.fold("es", "computer") == "computer"


def test_classes_are_named_by_the_base_normalizer():
    assert maps.latin_class("hi", "It's") == "it s"
    assert maps.latin_class("ja", "Wi-Fi") == "wi fi"


def test_japanese_is_read_by_character_and_other_languages_by_word():
    assert tokenization("ja") == "cjk_character" and tokenization("hi") == "word"
    assert tokenize("ラインstamp", "ja", "cjk_character") == ["ラ", "イ", "ン", "stamp"]
    assert tokenize("मेरा फ़ोन", "hi", "word") == ["मेरा", "फ़ोन"]


@pytest.mark.parametrize(
    "language,reference,hypothesis",
    [
        ("hi", "मैं ऑफ़ हूँ", "मैं off हूँ"),  # ऑफ़ is put in the class "of", but "off" is also one of its targets
        ("hi", "मैं ऑफ़ हूँ", "मैं of हूँ"),
        ("hi", "मैं off हूँ", "मैं ऑफ़ हूँ"),
        ("ta", "அந்த சீட் தான்", "அந்த seat தான்"),  # சீட் is "cheat" and "seat"
        ("ta", "அந்த seat தான்", "அந்த சீட் தான்"),
        ("te", "ఒక్క వెయిట్", "ఒక్క weight"),  # వెయిట్ is "wait" and "weight"
    ],
)
def test_a_native_spelling_matches_every_one_of_its_targets(language, reference, hypothesis):
    pair = normalize_pair(reference, hypothesis, language)
    assert pair.hypothesis == pair.reference


def test_two_targets_of_one_native_spelling_stay_different_words():
    pair = normalize_pair("அந்த seat தான்", "அந்த cheat தான்", "ta")
    assert pair.hypothesis == "அந்த cheat தான்"


def test_the_class_a_native_spelling_is_put_in_does_not_depend_on_row_order():
    rows = [{"native": "ऑफ़", "target": "of", "occurrences": "3"}, {"native": "ऑफ़", "target": "off", "occurrences": "1"}]
    picked = set()
    for ordered in (rows, rows[::-1]):
        canonical, classes = maps._representatives("hi", ordered)
        picked.add(maps._folding_class("ऑफ़", classes["ऑफ़"], canonical))
    assert picked == {"of"}
