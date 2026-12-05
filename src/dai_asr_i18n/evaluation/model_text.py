"""Clean one model transcript segment the way the leaderboard did before scoring it.

The leaderboard cleans every model segment with its transcript cleaner ("silverify") before normalizing
and scoring it. This module is a line-for-line Python port of that cleaner: the pure-text function
`silverifyText` and the two steps applied after it (dropping localized unintelligible markers, and
emptying a segment that is only a malformed speaker token). Each segment is cleaned separately, before
segments are joined. Only text changes; segment timings and speaker labels do not.

Source: davidai-ml `asr-benchmark/execution-phase/vendor/silverify/silverify-text.ts` (which mirrors the
production service) and `src/carrara/asr/scoring/silverify.py`, at the version that includes davidai-ml
#504 (a tag opener that never closes keeps the words after it). Comments give the original step numbers.

JavaScript regex semantics are kept where Python's differ: `\\d` and `\\b` are ASCII-only (written as
`[0-9]` and explicit lookarounds), and `$` means end of string (written `\\Z`).
"""

from __future__ import annotations

import regex

# The harness's localized unintelligible tag per language (default: English).
UNINTELLIGIBLE_TAG = {
    "EN": "unintelligible",
    "ES": "ininteligible",
    "AR": "غير-مفهوم",
    "BN": "অবোধগম্য",
    "DE": "unverständlich",
    "FR": "inintelligible",
    "HI": "अस्पष्ट",
    "ID": "sulit-dipahami",
    "IT": "incomprensibile",
    "KO": "이해할 수 없음",
    "MR": "अगम्य",
    "PT": "ininteligível",
    "RU": "неразборчиво",
    "TA": "புரியவில்லை",
    "TE": "అర్ధం-కాని-మాటలు",
    "TH": "คำพูดที่ฟังไม่เข้าใจ",
    "TL": "hindi-maintindihan",
    "TR": "anlaşılmayan konuşma",
    "VI": "không rõ",
    "ZH": "听不清",
    "JA": "聞き取り不可",
}

NO_SPACE_SCRIPT_RE = regex.compile("[\u0e00-\u0e7f\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
KOREAN_SCRIPT_RE = regex.compile("[\uac00-\ud7af]")
PUNCT_AFTER_RE = regex.compile("[,\u060c.\u3002\uff01\uff1f!?;\uff1b:\uff1a)\uff09\\]}>\u0964\u0965\"'\u061f\u061b]")
THAI_RE = regex.compile("[\u0e00-\u0e7f]")
NUMBER_RE = regex.compile(r"\p{N}")
ASCII_DIGIT_RE = regex.compile("[0-9]")

INTERROBANG_PLACEHOLDER = "\ue002"
ELLIPSIS_PLACEHOLDER = "\ue001"
ELISION_BEFORE_TAG_MARK = "\ue003"


def _at(text: str, index: int) -> str:
    return text[index] if 0 <= index < len(text) else ""


def strip_spacing(match: str, offset: int, full: str) -> str:
    """`stripSpacing`: what a removed tag (with its optional surrounding spaces) is replaced by."""
    has_leading, has_trailing = match.startswith(" "), match.endswith(" ")
    if not has_leading and not has_trailing:
        return ""
    before = _at(full, offset - 1) if offset > 0 else ""
    after = _at(full, offset + len(match))
    before_is_thai = bool(before) and bool(THAI_RE.search(before))
    after_is_thai = bool(after) and bool(THAI_RE.search(after))
    before_is_digit = bool(before) and bool(NUMBER_RE.search(before))
    after_is_digit = bool(after) and bool(NUMBER_RE.search(after))
    if (before and NO_SPACE_SCRIPT_RE.search(before)) or (after and NO_SPACE_SCRIPT_RE.search(after)):
        if before == "-":
            return " " if has_leading else ""
        # Thai keeps a space between digits and Thai script ("6 เดือน"); CJK does not ("5個").
        if (before_is_thai and after_is_digit) or (before_is_digit and after_is_thai):
            return " "
        return ""
    # Korean: a digit before and a Hangul syllable after means the tag gave the number's
    # pronunciation (1 {PRO: 한} 명): attach the digit to its counter (1명).
    if before and ASCII_DIGIT_RE.search(before) and after and KOREAN_SCRIPT_RE.search(after):
        return ""
    if not (has_leading and has_trailing) and after and PUNCT_AFTER_RE.search(after):
        return ""
    if has_leading and not has_trailing and after == "-":
        return ""
    return " "


def _strip_tag(m: regex.Match[str]) -> str:
    return strip_spacing(m.group(0), m.start(), m.string)


_ELISION = {
    "IT": regex.compile("(?<!(?<![A-Za-z0-9_])[Pp]o)([\u2019'\u02bc])(?= +[\\[\uff3b\u3010<{])"),
    "FR": regex.compile("([\u2019'\u02bc])(?= +[\\[\uff3b\u3010<{])"),
}
_BRACKET_TAG = regex.compile(
    " ?\\[([^\\[\\]]*)\\] ?| ?[\uff3b]([^\uff3b\uff3d]*)[\uff3d] ?| ?[\u3010]([^\u3010\u3011]*)[\u3011] ?"
)
_TIMESTAMP = regex.compile("[0-9]+:[0-9]+:[0-9]+")
_STYLE_TAG = regex.compile(" ?</?[^<>]+> ?")
_NOTE_TAG = regex.compile(" ?\\{\\{[^{}]*\\}\\} ?")
_BRACE_TAG = regex.compile(" ?\\{[^}]+\\} ?")
_BARE_LABEL = regex.compile(
    "(?<![\\p{L}\\p{M}\\p{N}_])(?:PRO|MIS|SIC|\u0421\u041a\u0410\u0417|\u0418\u0421\u041a\u0410\u0416|"
    "\u0909\u091a\u094d\u091a\u093e\u0930|\u0905\u092a\u092d\u094d\u0930\u0902\u0936|\ubc1c\uc74c)\\s?:\\s*"
)
_ARABIC_LABEL = regex.compile("\\s?:(?:PRO|MIS)(?![A-Za-z0-9_])")
_EMPHASIS = regex.compile(" ?\\*([^*]+)\\* ?")
_FRENCH_ELISION_CLOSE = regex.compile(ELISION_BEFORE_TAG_MARK + " *(?=[a-zA-Z\u00c0-\u024f])")


def _emphasis(m: regex.Match[str]) -> str:
    match, word, offset, full = m.group(0), m.group(1), m.start(), m.string
    has_leading, has_trailing = match.startswith(" "), match.endswith(" ")
    if not has_leading and not has_trailing:
        return word
    char_before = _at(full, offset - 1) if offset > 0 else ""
    char_after = _at(full, offset + len(match))
    keep_leading = has_leading and not (char_before and NO_SPACE_SCRIPT_RE.search(char_before))
    keep_trailing = has_trailing and not (char_after and NO_SPACE_SCRIPT_RE.search(char_after))
    return (" " if keep_leading else "") + word + (" " if keep_trailing else "")


def _zwnj_run(m: regex.Match[str]) -> str:
    full, start, end = m.string, m.start(), m.end()
    before = _at(full, start - 1) if start > 0 else ""
    after = _at(full, end)
    if regex.match(r"\s", before) or regex.match(r"\s", after):
        return ""
    if regex.match(r"[\p{P}\p{S}]", before) or regex.match(r"[\p{P}\p{S}]", after):
        return ""
    return "\u200c"


def _zh_period(m: regex.Match[str]) -> str:
    before3 = m.string[max(0, m.start() - 3) : m.start()]
    return m.group(0) if "." in before3 else "\u3002"


def silverify_text(text: str, unintelligible_tag: str, lang: str = "") -> str:
    """`silverifyText`: one segment's text after the cleaner. `lang` is the uppercase language code."""
    result = text

    # 0. English [unintelligible] becomes the localized tag, which survives bracket stripping.
    if unintelligible_tag != "unintelligible":
        result = result.replace("[unintelligible]", f"[{unintelligible_tag}]")

    # 0b. Protect pre-existing ?! clusters from the dedup step.
    result = result.replace("?!", INTERROBANG_PLACEHOLDER)

    # 0c. Italian/French: mark an elision apostrophe followed by a tag.
    if lang in _ELISION:
        result = _ELISION[lang].sub("\\1" + ELISION_BEFORE_TAG_MARK, result)

    # 1. Strip bracket tags except the localized unintelligible tag and timestamps.
    def bracket(m: regex.Match[str]) -> str:
        content = next((g for g in m.groups() if g is not None), "")
        if content == unintelligible_tag or content.startswith(f"{unintelligible_tag} "):
            return m.group(0)
        if _TIMESTAMP.fullmatch(content):
            return m.group(0)
        return strip_spacing(m.group(0), m.start(), m.string)

    result = _BRACKET_TAG.sub(bracket, result)

    # 2. Style/delivery tags; 2b. {{ ... }} reviewer notes; 3+4. all {...} tags.
    result = _STYLE_TAG.sub(_strip_tag, result)
    result = _NOTE_TAG.sub(_strip_tag, result)
    result = _BRACE_TAG.sub(_strip_tag, result)

    # 3b. Bare pronunciation/misspeak labels (all localized variants); Arabic ":PRO" / ":MIS".
    result = _BARE_LABEL.sub("", result)
    result = _ARABIC_LABEL.sub("", result)

    # 5. Emphasis *word* -> word; 5b. bare runs of asterisks.
    result = _EMPHASIS.sub(_emphasis, result)
    result = regex.sub(r"\*{2,}", "", result)

    # 6. Duplicate commas; 6b. period + comma; 6c. Arabic comma after sentence punctuation.
    result = regex.sub(r"([,,])\s*[,,]", r"\1", result)
    result = regex.sub("\\.([,,\u060c\u3001])", ".", result)
    result = regex.sub("([,,\u060c\u3001])\\.", ".", result)
    if lang == "AR":
        result = regex.sub("([.!?\u061f])\\s*\u060c", r"\1", result)

    # 7. Dashes before sentence-ending punctuation; 8. double spaces.
    result = regex.sub("--\\s*([.\u3002\uff0e])", r"\1", result)
    result = regex.sub(" {2,}", " ", result)

    # 6d. Consecutive punctuation, with the ellipsis protected.
    spaced = lang not in ("ZH", "JA", "TH")
    if spaced:
        result = regex.sub(r"(?<!\p{N})\.{3,}", ELLIPSIS_PLACEHOLDER, result)
        result = regex.sub("(?<!\\p{N})([.!?\u061f])\\s*([.!?\u061f,\u060c,\u3001]\\s*)+", r"\1", result)
        result = regex.sub("([,,\u060c\u3001])\\s*([.!?\u061f,\u060c,\u3001]\\s*)+", r"\1", result)

    # 9. Space before comma/period punctuation (a decimal ".2" is kept).
    result = regex.sub(" ([,\u060c\u3002\uff0e\u0964\u0965])", r"\1", result)
    result = regex.sub(r" \.(?!\p{N})", ".", result)

    if spaced:
        # 9b. Leading comma-like punctuation; 9c. one leading period before text.
        result = regex.sub("^\\s*[,,\u060c\u3001]+\\s*", "", result, count=1)
        result = regex.sub(r"^\s*\.(?=\s*\p{L})", "", result, count=1)
        # 9d. A space after comma-like punctuation (not digit,digit or before closing quotes/brackets).
        result = regex.sub(
            "([,\u060c])(?=[^\\s\\p{N}.,\u060c\u3002\uff0e!?\u061f;:\"')\\]}>\u00bb\u201c\u201d\u2019])", r"\1 ", result
        )
        result = regex.sub("(?<!\\p{N})([,\u060c])(?=\\p{N})", r"\1 ", result)
        # 9e. A space after sentence-ending punctuation when text continues (a decimal is kept).
        result = regex.sub("([!?\u061f])(?=[^\\s\"')\\]}>\u00bb\u201c\u201d\u2019])", r"\1 ", result)
        result = regex.sub("(?<!\\p{N})(\\.)(?=[^\\s\"')\\]}>\u00bb\u201c\u201d\u2019])", r"\1 ", result)
        result = regex.sub(" {2,}", " ", result)

    # 9f. Arabic: orphaned leading Arabic commas.
    if lang == "AR":
        result = regex.sub("^[\\s\u200e\u200f\u061c]*\u060c+\\s*", "", result, count=1)

    # 10. Non-breaking spaces; 11-15. dash normalization.
    result = result.replace("\u00a0", " ")
    result = regex.sub("-{3,}", "--", result)
    result = regex.sub("--\\s*([.,;:!?\u3002\u3001\uff1b\uff1a\uff01\uff1f,\u060c\u0964\u0965])", r"\1", result)
    result = regex.sub(r"(\S)\s+--", r"\1--", result)
    result = regex.sub('--(?![-\\s\u3000"\'"\u201d\u2019]|\\Z)', "-- ", result)
    result = regex.sub("-{3,}", "--", result)
    result = regex.sub('--(?![-\\s\u3000"\'"\u201d\u2019]|\\Z)', "-- ", result)
    result = regex.sub(" {2,}", " ", result)

    # Spaces before punctuation: French keeps them before ; : ! ?, Thai before ! ?.
    if lang == "FR":
        result = regex.sub(" ([,\u060c\u3002\uff0e\u0964\u0965])", r"\1", result)
    elif lang == "TH":
        result = regex.sub(" ([,\u060c\u3002\uff0e\u0964\u0965;\uff1b:\uff1a])", r"\1", result)
    else:
        result = regex.sub(" ([,\u060c\u3002\uff0e\u0964\u0965;\uff1b:\uff1a!\uff01?\uff1f])", r"\1", result)
    result = regex.sub(r" \.(?!\p{N})", ".", result)

    # Italian/French: close the space a removed tag left after an elision apostrophe.
    result = _FRENCH_ELISION_CLOSE.sub("", result)
    result = result.replace(ELISION_BEFORE_TAG_MARK, "")

    result = result.replace(ELLIPSIS_PLACEHOLDER, "...")
    result = result.replace(INTERROBANG_PLACEHOLDER, "?!")

    # A leading ellipsis attaches to the next word: "... word" -> "...word".
    result = regex.sub("^(\\.{3}|\u2026)\\s+", r"\1", result, count=1)

    # Thai: spaces around ? and !.
    if lang == "TH":
        result = regex.sub("([!?\uff01\uff1f])(?![\\s!?\uff01\uff1f,.\"')\\]}>]|\\Z)", r"\1 ", result)
        result = regex.sub("(?<![\\s!?\uff01\uff1f])([!?\uff01\uff1f])", r" \1", result)

    # Telugu: zero-width non-joiner runs.
    if lang == "TE":
        result = regex.sub("\u200c{2,}", _zwnj_run, result)

    # Chinese: six periods to an ellipsis, comma spacing, sentence periods to full width.
    if lang == "ZH":
        result = regex.sub(r"\.{6}", "\u2026\u2026", result)
        result = regex.sub(r"(?<![0-9]),\s?(?![0-9])", ",", result)
        result = regex.sub(r"(?<=[\p{L}\p{N}])\.(?![.0-9])", _zh_period, result)

    # Japanese/Chinese: a space around the unintelligible tag unless punctuation is next to it.
    if lang in ("JA", "ZH"):
        tag_re = regex.compile("(\\[(?:" + regex.escape(unintelligible_tag) + ")(?:\\s[^\\]]*)?\\])")
        cjk_punct = regex.compile("[,,\u3001.\u3002\uff0e\uff01\uff1f!?;\uff1b:\uff1a)\uff09\\]}>\"'\"\"'']")

        def space_tag(m: regex.Match[str]) -> str:
            before = _at(m.string, m.start() - 1) if m.start() > 0 else ""
            after = _at(m.string, m.end())
            out = m.group(0)
            if before and before != " " and not cjk_punct.search(before):
                out = " " + out
            if after and after != " " and not cjk_punct.search(after):
                out = out + " "
            return out

        result = tag_re.sub(space_tag, result)

    return result.strip()


# --- The two steps applied after silverifyText (silverify.py) -------------------------------------------

_TAG_NAMES = "|".join(regex.escape(t) for t in sorted(set(UNINTELLIGIBLE_TAG.values())))
_MARKER_RE = regex.compile(
    r"\s*(?:"
    + "|".join(
        regex.escape(left)
        + r"\s*(?:"
        + _TAG_NAMES
        + r")(?:\s[^"
        + regex.escape(left + right)
        + r"]*)?\s*"
        + regex.escape(right)
        for left, right in (("[", "]"), ("［", "］"), ("【", "】"))
    )
    + r")\s*"
)
_WS_RE = regex.compile(r"\s+")
_SPEAKER_CONTROL_FRAGMENT = regex.compile(r"speaker_[A-Z]\|>")


def drop_unintelligible(text: str) -> str:
    """Remove unintelligible markers; close the gap only next to Chinese, Japanese or Thai script."""
    if not text:
        return text

    def repl(m: regex.Match[str]) -> str:
        before = _at(text, m.start() - 1) if m.start() > 0 else ""
        after = _at(text, m.end())
        if not before or not after:
            return ""
        if NO_SPACE_SCRIPT_RE.search(before) or NO_SPACE_SCRIPT_RE.search(after):
            return ""
        return " "

    return _WS_RE.sub(" ", _MARKER_RE.sub(repl, text)).strip()


def drop_speaker_control_fragment(text: str) -> str:
    """A segment that is only a malformed speaker token (speaker_A|>) becomes empty."""
    return "" if _SPEAKER_CONTROL_FRAGMENT.fullmatch(text.strip()) else text


def clean_model_segment(text: str, language: str | None) -> str:
    """One model segment's text after the leaderboard's cleaner."""
    lang = (language or "").split("-")[0].upper()
    tag = UNINTELLIGIBLE_TAG.get(lang, "unintelligible")
    return drop_speaker_control_fragment(drop_unintelligible(silverify_text(text, tag, lang)))


def clean_model_segments(blob: dict, language: str | None) -> dict:
    """A copy of a prepared prediction whose segment texts are cleaned; the input is not changed."""
    if not blob:
        return blob
    out = dict(blob)
    verbatim = blob.get("verbatim")
    if isinstance(verbatim, dict) and isinstance(verbatim.get("segments"), list):
        out["verbatim"] = {
            **verbatim,
            "segments": [
                {**s, "text": clean_model_segment(s.get("text") or "", language)} if isinstance(s, dict) else s
                for s in verbatim["segments"]
            ],
        }
    if isinstance(blob.get("physical_channel_blobs"), list):
        out["physical_channel_blobs"] = [clean_model_segments(b, language) for b in blob["physical_channel_blobs"]]
    return out
