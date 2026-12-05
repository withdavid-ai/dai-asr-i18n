"""The normalizer version option: ``v2`` (this release, the default) and ``v1`` (release 1.2.0, verbatim)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dai_asr_i18n.cli import main
from dai_asr_i18n.normalization import (
    base_normalizer,
    canonical_version,
    normalization_manifest,
    normalize,
    normalize_pair,
    normalize_with_metadata,
    normalizer_for_key,
    normalizer_for_language,
    v1,
)

FIXTURES = Path(__file__).parent / "fixtures"
V1_DIR = Path(v1.__file__).parent

# sha256 of each file at release 1.2.0 (commit b81d2db), before the import paths were pointed into the v1 package.
V1_SOURCES = {
    "base.py": ("normalization/base.py", "42b2c5028ea8d079cb765258db9004f3eacb8619efce4b1d26beb57d3b0f534d"),
    "cleanup.py": ("normalization/cleanup.py", "06a3d32a05b298276c32079ab3bfd18cf6218376a8580318eb5302efb6efda31"),
    "languages.py": ("normalization/languages.py", "208940aaa0336d1ebcdde32f6f0057d7ccebe7f56401ec24801fd2bb58833a4d"),
    "profiles.py": ("normalization/profiles.py", "1fcc1da2680f046016870225d7a47f8eb84a81eb457f675b87d0d979f2a23144"),
    "resolver.py": ("normalization/resolver.py", "f409d4319b7158b0e56d2a0e0ee5214e19cc09a0df14405b3dd5f53b5768575f"),
    "package_languages.py": ("languages.py", "8402fd0dfe235f1e5cecc31a0395099c21263e461d23420ac119f8323fb96ac5"),
    "policies.py": ("policies.py", "335d7e9659669b6f28bd5d0f0694f28c6dc103e1a1d8ea0a5e398c57d790f937"),
}
IMPORT_REWRITES = [
    ("from dai_asr_i18n.normalization.v1.package_languages import", "from dai_asr_i18n.languages import"),
    ("from dai_asr_i18n.normalization.v1.policies import", "from dai_asr_i18n.policies import"),
    ("dai_asr_i18n.normalization.v1.", "dai_asr_i18n.normalization."),
]


@pytest.mark.parametrize("name", sorted(V1_SOURCES))
def test_v1_files_are_release_1_2_0_verbatim_except_import_paths(name):
    text = (V1_DIR / name).read_bytes().decode("utf-8")
    for vendored, original in IMPORT_REWRITES:
        text = text.replace(vendored, original)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == V1_SOURCES[name][1]


def test_v1_package_holds_only_the_vendored_files():
    assert {path.name for path in V1_DIR.glob("*.py")} == {*V1_SOURCES, "__init__.py"}


def test_v1_matches_release_1_2_0_output():
    golden = json.loads((FIXTURES / "normalizer-v1-golden.json").read_text(encoding="utf-8"))
    assert golden["cases"]
    for case in golden["cases"]:
        actual = normalize(case["text"], case["language"], case["profile"], version="v1")
        assert actual == case["expected"], case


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
        v1.POLICY_ID,
        "v1",
    )
    assert v1.POLICY_ID == "dai-asr-i18n-normalization-v9"
    assert result.to_dict()["version"] == "v1"
    assert normalize_with_metadata("Hello", "en", "whisper_baseline", version="v1").policy == "stock-whisper"


def test_v1_pair_normalizes_each_side_on_its_own():
    pair = normalize_pair("aus'm Haus", "ausm Haus", "de", version="v1")
    assert (pair.reference, pair.hypothesis, pair.rewrites, pair.version) == ("aus m haus", "ausm haus", (), "v1")
    assert pair.reference == normalize("aus'm Haus", "de", version="v1")
    v2_pair = normalize_pair("aus'm Haus", "ausm Haus", "de")
    assert (v2_pair.hypothesis, v2_pair.version) == ("aus'm haus", "v2")
    assert v2_pair.rewrites


def test_normalizer_objects_come_from_the_selected_version():
    assert isinstance(normalizer_for_language("hi", version="v1"), v1.DaiAsrI18nNormalizer)
    assert isinstance(base_normalizer("hi", version="v1"), v1.DaiAsrI18nNormalizer)
    assert type(normalizer_for_key("arabic", version="v1")).__module__ == "dai_asr_i18n.normalization.v1.languages"
    assert type(normalizer_for_key("arabic")).__module__ == "dai_asr_i18n.normalization.languages"
    assert base_normalizer("hi") is base_normalizer("hi", version="v2")


def test_manifest_per_version():
    v2_manifest = normalization_manifest(include_opencc_hashes=False)
    assert v2_manifest["normalizer_version"] == "v2"
    assert "steps" in v2_manifest
    v1_manifest = normalization_manifest(include_opencc_hashes=False, version="v1")
    assert v1_manifest["normalizer_version"] == "v1"
    assert v1_manifest["policy"] == v1.POLICY_ID
    assert v1_manifest["v1_release"] == "1.2.0"
    assert v1_manifest["dai_asr_i18n_normalizers"] == dict(sorted(v1.DAI_ASR_I18N_NORMALIZERS.items()))
    assert len(v1_manifest["dai_asr_i18n"]["v1_implementation_sha256"]) == 64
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
