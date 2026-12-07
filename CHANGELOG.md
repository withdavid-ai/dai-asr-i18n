# Changelog

## 2.2.0

Scores are not comparable with 2.1.0: the scoring policy changed (`dai-asr-i18n-offline-scoring-v5`). A run
directory written by an earlier version cannot be resumed; start a new one.

- Model transcripts are cleaned before text scoring, as the leaderboard does: each segment goes through a
  Python port of the leaderboard's transcript cleaner (silverify: tag, label, emphasis and unintelligible-marker
  removal, punctuation and dash spacing, and the Telugu, Chinese, Japanese, Thai, Arabic, Korean, Italian and
  French rules), then is normalized. WER, CER, SER and cpWER read the cleaned text; timing metrics and the
  stored output are unchanged. The port matches the TypeScript cleaner string for string on 1,932,077 segments
  (`tests/fixtures/silverify-parity.json` pins 48 rule cases).
- Normalizer versions. Every normalization function takes `version="v2"` (the default, unchanged behavior)
  or `version="v1"`, the normalizer of the original DAI-ASR-I18N benchmark (every 1.x release, unchanged from
  the first release through 1.2.0); any other value raises `ValueError`. The CLI's `normalize` and
  `manifest` commands take `--normalizer-version v1|v2`. v1 is `base_normalizer` (the 1.x per-language
  cleanup that 2.x keeps), reported under the original policy `dai-asr-i18n-normalization-v9`. Its output
  matches 1.2.0 from PyPI on every fixture text in every language (`tests/fixtures/normalizer-v1-golden.json`,
  9,912 cases).
- `NormalizationResult` and `PairNormalizationResult` gain a `version` field, and the manifest records
  `normalizer_version`. v2 output is unchanged.
- A single sample whose reference is empty and whose hypothesis is not gets a headline-metric `value` (WER, or CER for zh, ja, ko and th) of its
  insertions over `expected_reference_units`: the language's reference speaking rate per speaker channel,
  measured on the ASRBench public set, times the clip's minutes and the speaker channels scored. Before, the
  value was 1.0 (`score_sample`) or null (`run`'s dual rows). Numerators, denominators and pooled rates are
  unchanged; the value is capped at 100% like every text score; other metrics and cpWER/cpCER/cpSER are unchanged.
- Nemotron 3.5 Transcribe DER, JER and speaker counts use the model's own diarization timeline
  (`provider_meta[*].ctc_timestamps.diarization`) when `provider` is `nemotron_transcribe35` or
  `nemotron_transcribe35_speakers`, as the leaderboard does. Before, they used its word timings and refused
  clips whose word alignment failed. Other models' scores are unchanged.
- Dataset pulls accept an optional `version` column on release rows and keep it in each clip's
  metadata.
- Dataset pulls accept an optional `transcript` column: the scored human transcript per speaker, without
  timings. When present it is the WER, CER and cpWER reference; DER and timing metrics still use
  `word_alignments`.
- `run` scores a failed request as 100% error in WER, CER and cpWER (`track_status: failure_100` in
  `scores.jsonl`), as the leaderboard does, instead of leaving the clip out. Failed requests get no DER.
- Every WER, CER and cpWER score is capped at 100% of its reference length, as the leaderboard does, in
  `run`, `score` and the library, `score_sample` included: `numerator` and `value` are capped per track
  before pooling, and `numerator_uncapped` keeps the raw error count. Edit counts are unchanged.
- Voxtral's transcript text is its speaker segments joined with spaces, as the leaderboard scores it.
  Its top-level `text` drops the space between segments, gluing two words into one.
- The model catalog (`dai-asr-i18n models`) lists Scribe v2 and pyannote Precision-3, which already had run
  profiles, and is no longer fixed at 16 models. Its version is now `dai-asr-i18n-model-configs-v3`.

## 2.1.0

Scores are not comparable with 2.0.0: the normalization policy changed (`dai-asr-i18n-normalization-v11`).

- Pair normalization no longer transliterates: a loanword the model writes in another script than the
  reference (hi, mr, bn, ta, te, ar, ko, ru, ja, th) is no longer rewritten into the reference's spelling,
  so it now counts as an error.
- The transliteration maps and their fingerprint in the manifest (`resources.transliteration_maps_sha256`) are
  removed.
- Apostrophes against the reference (de, tl, tr) are unchanged and are now the only pair rule.

## 2.0.0

Scores are not comparable with 1.x: the normalization and scoring policies changed
(`dai-asr-i18n-normalization-v10`, `dai-asr-i18n-offline-scoring-v4`).

- New benchmark normalizer (the `dai_asr_i18n` profile). Each language's transform runs first, then one
  step per rule: event parentheses, apostrophes, spaced clitics, Russian ё, Thai mark order, Japanese
  characters and long vowels, native digits, punctuation, and English leading zeros. Only event
  parentheticals lose their contents. English keeps contractions and fillers as written.
- Pair normalization (`normalize_pair`, `dai-asr-i18n normalize --reference`). The hypothesis takes the
  reference's spelling of a loanword written in the other script (hi, mr, bn, ta, te, ar, ko, ru, ja, th)
  or of a stretch that differs only by apostrophes (de, tl, tr). The reference never changes, and a
  rewrite that would add an error is not made. `score_pair`, cpWER/cpCER/cpSER and the evaluation runner
  score through it.
- `DaiAsrI18nNormalizer` is now the benchmark pipeline; the 1.x per-language cleanup class is
  `LanguageNormalizer`. Benchmark normalizer keys are prefixed `dai_asr_i18n:`.
- The manifest records the pipeline steps and the sha256 of the event list and transliteration maps.
- New dependency: `pythainlp==5.3.4`.

## 1.2.0 - Unreleased

- Updated Pyannote integration.
- Added security bug fixes.
- Updated the CLI.

## 1.1.0

- Updated DER numbers.

## 1.0.0

- Initial release.
