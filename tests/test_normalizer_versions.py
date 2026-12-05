"""The normalizer version option: ``v2`` (this release, the default) and ``v1`` (the 1.2.0 normalizer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dai_asr_i18n.cli import main
from dai_asr_i18n.normalization import (
    DAI_ASR_I18N_NORMALIZERS,
    V1_POLICY_ID,
    LanguageNormalizer,
    base_normalizer,
    canonical_version,
    normalization_manifest,
    normalize,
    normalize_pair,
    normalize_with_metadata,
    normalizer_for_key,
    normalizer_for_language,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("profile", ["dai_asr_i18n", "whisper_baseline"])
def test_v1_matches_release_1_2_0_output(profile):
    """Every fixture text in every language, against dai-asr-i18n 1.2.0's own output."""

    golden = json.loads((FIXTURES / "normalizer-v1-golden.json").read_text(encoding="utf-8"))
    mismatches = [
        (language, text, expected, normalize(text, language, profile, version="v1"))
        for language in golden["languages"]
        for text, expected in zip(golden["texts"], golden["expected"][profile][language], strict=True)
        if normalize(text, language, profile, version="v1") != expected
    ]
    assert len(golden["texts"]) * len(golden["languages"]) > 4000
    assert not mismatches, mismatches[:5]


@pytest.mark.parametrize("version", ["v3", "1", "2", "v1.2.0", "", "latest", None, 1])
def test_only_v1_and_v2_exist(version):
    with pytest.raises(ValueError, match="unknown normalizer version"):
        canonical_version(version)
    with pytest.raises(ValueError, match="unknown normalizer version"):
        normalize("hello", "en", version=version)


def test_default_is_v2():
    text = "(laughs) Call me at (02) 8012-3456, OK?"
    assert normalize(text, "en") == normalize(text, "en", version="v2") == "call me at 02 8012 3456 ok"
    assert normalize(text, "en", version="v1") == "call me at 8012 3456 ok"
    assert normalize_with_metadata(text, "en").version == "v2"


def test_v1_metadata_records_the_v1_policy():
    result = normalize_with_metadata("Hello", "en", version="v1")
    assert (result.text, result.normalizer, result.policy, result.version) == (
        "hello",
        "whisper_english",
        V1_POLICY_ID,
        "v1",
    )
    assert V1_POLICY_ID == "dai-asr-i18n-normalization-v9"
    assert result.to_dict()["version"] == "v1"
    assert normalize_with_metadata("Hello", "en", "whisper_baseline", version="v1").policy == "stock-whisper"


def test_v1_pair_normalizes_each_side_on_its_own():
    pair = normalize_pair("aus'm Haus", "ausm Haus", "de", version="v1")
    assert (pair.reference, pair.hypothesis, pair.rewrites, pair.version) == ("aus m haus", "ausm haus", (), "v1")
    assert pair.reference == normalize("aus'm Haus", "de", version="v1")
    v2_pair = normalize_pair("aus'm Haus", "ausm Haus", "de")
    assert (v2_pair.hypothesis, v2_pair.version) == ("aus'm haus", "v2")
    assert v2_pair.rewrites


def test_v1_is_the_base_normalizer():
    assert normalizer_for_language("hi", version="v1") is base_normalizer("hi")
    assert isinstance(normalizer_for_language("hi", version="v1"), LanguageNormalizer)
    assert not isinstance(normalizer_for_language("hi"), LanguageNormalizer)
    assert base_normalizer("hi", version="v1") is base_normalizer("hi", version="v2")
    assert normalizer_for_key("arabic", version="v1") is normalizer_for_key("arabic")
    assert normalizer_for_language("hi", "whisper_baseline", version="v1") is normalizer_for_language(
        "hi", "whisper_baseline"
    )
    with pytest.raises(ValueError, match="unknown normalizer version"):
        normalizer_for_key("arabic", version="v3")
    with pytest.raises(ValueError, match="unknown normalizer version"):
        base_normalizer("hi", version="v3")


def test_manifest_per_version():
    v2_manifest = normalization_manifest(include_opencc_hashes=False)
    assert v2_manifest["normalizer_version"] == "v2"
    assert "steps" in v2_manifest
    v1_manifest = normalization_manifest(include_opencc_hashes=False, version="v1")
    assert v1_manifest["normalizer_version"] == "v1"
    assert v1_manifest["policy"] == V1_POLICY_ID
    assert v1_manifest["v1_release"] == "1.2.0"
    assert v1_manifest["dai_asr_i18n_normalizers"] == dict(sorted(DAI_ASR_I18N_NORMALIZERS.items()))
    assert not {"steps", "pair_steps", "resources", "pair_normalization"} & set(v1_manifest)


def test_cli_normalizer_version(capsys):
    assert main(["normalize", "--language", "en", "--normalizer-version", "v1", "(laughs) at (02) 8012"]) == 0
    assert capsys.readouterr().out == "at 8012\n"
    assert main(["normalize", "--language", "en", "(laughs) at (02) 8012"]) == 0
    assert capsys.readouterr().out == "at 02 8012\n"
    assert (
        main(["normalize", "-l", "de", "--normalizer-version", "v1", "--reference", "aus'm Haus", "--json", "ausm"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["version"] == "v1"
    assert main(["manifest", "--no-resource-hashes", "--normalizer-version", "v1"]) == 0
    assert json.loads(capsys.readouterr().out)["normalizer_version"] == "v1"
    with pytest.raises(SystemExit):
        main(["normalize", "--language", "en", "--normalizer-version", "v3", "x"])
