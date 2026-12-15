# Changelog

## Unreleased

- Pair normalization transliterates again (normalization policy `dai-asr-i18n-normalization-v11` → `v12`). A
  loanword the model writes in a different script from the reference ("computer" against "कंप्यूटर") takes the
  reference's spelling of it and counts as correct, in hi, mr, bn, ta, te, ar, ko, ru, ja and th. Scores in those
  languages are not comparable with 2.1.0 and 2.2.0.
  - The maps hold only the loanwords of the benchmark's public references (v1 public, its replacement clips and
    v2 public), each one reviewed by QA: 4,172 loanword rows, 9 native-word guards and 3,922 preferred
    spellings. A loanword they do not hold is not matched.
  - A native spelling with several targets matches each of them (Tamil சீட் is "cheat" and "seat"; Hindi ऑफ़
    is "of" and "off"). Which class it is put in no longer depends on the file's row order.
  - The `v1` normalizer is unchanged: it has no pair steps.
- MAI-Transcribe-2.5: the `mai-transcribe-2.5` backend, the `mai-transcribe-2.5` run profile and the
  `mai_transcribe_25` catalog entry. It calls Azure Speech's transcribe API (api-version 2025-10-15) with
  enhanced mode on model `MAI-Transcribe-2.5`, the clip's language as its locale (Tagalog as `fil`), speaker
  diarization and word timestamps. `transcribeStyle` is not sent, so the service default applies. Needs
  `AZURE_SPEECH_KEY` and `AZURE_SPEECH_ENDPOINT`.
- Hosted API requests make at most 4 attempts (was 6), as in the leaderboard runs' default. Transport errors,
  408, 409, 429 and 5xx are retried; other errors fail at once.
- Diarization scoring follows the 2026-12-07 leaderboard data. A failed mixed-audio request of a diarizing model
  now scores as a prediction of no speech: DER and JER 100% (all speech missed), speaker count accuracy 0 and a
  speaker count error equal to the number of reference speakers. Before, it had no diarization score. And
  `score_sample` applies the Gemini timing rule to every model on the mixed audio (`MIXED_AUDIO_TIMING_POLICY`):
  reversed words and segments count as missed speech, and when a provider reports incomplete word alignment (MAI's
  phrase text not covered by its words) only its timed words are activity. Before, both made DER unavailable.
  `hypothesis_timeline` keeps strict validation unless called with `missing_invalid=True`.
- Inkling through OpenRouter: the `inkling-openrouter` backend, the `inkling-openrouter` run profile and the `inkling`
  catalog entry. It sends the leaderboard run's request (verbatim prompt naming the clip's language, 16 kHz mono
  WAV, `temperature` 0, `max_tokens` 4096, reasoning off, zero-data-retention endpoints only) and splits clips
  over 165 s on silence. Needs `OPENROUTER_API_KEY`.
- Amazon Transcribe (`aws-transcribe` profile, `aws-transcribe` backend, catalog key `aws_transcribe`), with the
  leaderboard run's request: the clip's language pinned to one Transcribe code, WAV input, and speaker labels
  (`ShowSpeakerLabels`, `MaxSpeakerLabels = 10`) on the mono mix only. Transcribe reads audio from S3, so the
  backend uploads each channel to your own bucket, named by `AWS_TRANSCRIBE_BUCKET`, and deletes it after the job.
  Mono diarization is scored from its word timings, as the leaderboard did. Uses the `aws` extra.
- Backends can send a different request per channel: the runner calls `transcribe_channel`, which by default
  calls `transcribe`.
- pyannoteAI Precision-3 + Parakeet (`pyannote-precision-3-parakeet`, catalog key `pyannote_precision3_parakeet`):
  one pyannoteAI job per file, Precision-3 diarization with `parakeet-tdt-0.6b-v3` transcription, the leaderboard
  run's request (no language field; de, en, es, fr, it, pt and ru only). The `pyannote-api` backend now takes
  `transcription = true` configs; the speaker-labelled words are the transcript, and mixed-audio DER reads them as
  the leaderboard did. `deploy/modal_run.py` dispatches the transcribing `pyannote-api` configs.
- Nemotron 3.5 Transcribe gets the leaderboard row's full setup as `nemotron-3.5-transcribe-30b-a4b-live`: the
  verbatim prompt on the separated channels, and on mono NVIDIA's speaker-tagged benchmark prompt with
  `capture_ctc_timestamps` (backend options `mode` and `mono_mode = "speakers_nvidia"`). Mono text is scored on
  the speaker turns of the model's transcript after the loop guardrail, and DER on the model's speaker timeline.
  A mono reply that hits the token limit, or whose word alignment fails with no speaker timeline, is a failed
  request. The catalog entry now lists mono and diarization, and the `nemotron35-transcribe` Modal stack installs
  pythainlp for NeMo's Thai word alignment.
- Run profiles for the leaderboard models that had none. Each sends the request the leaderboard run sent:
  - Hosted: AssemblyAI STT 3.7 (`assemblyai-stt-3.7`), Azure LLM Speech with the verbatim prompt
    (`azure-llm-speech-verbatim-prompt`), Amazon Nova 2 Sonic in us-west-2 (`amazon-nova-2-sonic`), Reson8
    Rumble-2 (`reson8-rumble-2`), Scribe v3 (`elevenlabs-scribe-v3`), and Voxtral Mini and Small Transcribe 3.0
    (`mistral-voxtral-mini-transcribe-3.0`, `mistral-voxtral-small-transcribe-3.0`).
  - Open weights, at the leaderboard's checkpoint revisions: Parakeet TDT 0.6B v3 (`parakeet-tdt-0.6b-v3`),
    Nemotron 3.5 ASR (`nemotron-3.5-asr-streaming-0.6b`), Nemotron 3.5 Transcribe
    (`nemotron-3.5-transcribe-30b-a4b`, separate channels only), Cohere Transcribe 03-2026
    (`cohere-transcribe-03-2026`), Granite Speech 5.0 2B (`granite-speech-5.0-2b`) and SOV-Transcribe-1
    (`sov-transcribe-1`).
- Ten new backends: `assemblyai`, `azure-llm-speech`, `nova-sonic`, `reson8`, `nemo-parakeet-tdt`,
  `nemo-nemotron-asr`, `nemotron35-transcribe-vllm`, `cohere-transcribe-vllm`, `granite-speech-vllm` and
  `sov-transcribe-vllm`.
- The Voxtral backend sends `temperature` and `stream` only when a profile sets them, and takes
  `timestamp_field` (`timestamp_granularities` or `timestamp_granularities[]`). The Voxtral Mini Transcribe 2
  request is unchanged.
- The Voxtral 3.0 profiles send the leaderboard's language-pinned requests. The mono mix gets `diarize`,
  segment timestamps and the clip's `language`. With the new `separated_channels_verbatim` option, each
  physical channel gets only `model`, `language` and `verbatim=true`, with no diarization or timestamps, and is
  scored on the response's top-level `text`. The API does not accept `verbatim` together with `diarize`, so the
  mono request has no `verbatim`.
- The ElevenLabs backend accepts `no_verbatim`, `use_multi_channel`, `use_speaker_library`,
  `detect_speaker_roles`, `webhook`, `file_format` and `language_code_format` (`iso639-1`, the default, or
  `iso639-3`).
- The model catalog adds the 11 models above. Parakeet v3 and Nemotron 3.5 ASR are now pinned to a checkpoint
  revision and checksum.
- New `aws` extra for Nova 2 Sonic (Bedrock bidirectional streaming; Python 3.12 or later).
- `deploy/modal_run.py` dispatches the new hosted backends, and builds one open-weight GPU image per run
  with `DAI_ASR_I18N_MODAL_STACK` (`parakeet`, `nemotron-asr`, `nemotron35-transcribe`, `cohere`, `granite`,
  `sov`, `qwen`).
- Qwen3-ASR-1.7B runs as the leaderboard did (`qwen-vllm-whole-v1`): the author's vLLM image pinned by digest
  (torch 2.9.1, vLLM 0.14.0, qwen-asr 0.0.4, transformers 4.57.6) on an A100-80GB, one request per whole file
  up to 1,200 s, no output cap (65,536-token context), automatic language detection. A generation that hits the
  context limit fails the request. It was 120 s windows with a 2,048-token cap, which the leaderboard runs never
  used. Run it with `DAI_ASR_I18N_MODAL_STACK=qwen`.
- Run profiles now send what the leaderboard runs sent (checked against the stored ASR bench v1 redo and v2 requests):
  - Whisper large v3, Parakeet TDT 0.6B v3, Nemotron 3.5 ASR, Granite Speech 5.0 2B and SOV-Transcribe-1 also run
    the mixed mono track; gpt-4o-transcribe-diarize also runs ch1 and ch2 (the same request on every channel).
  - Whisper large v3 uses faster-whisper's temperature fallback schedule (0.0 to 1.0), which applied because the
    runs passed no temperature. It was a single temperature of 0.0.
  - pyannote Precision-3 sends only `transcription = false`, as the runs did; the seven other fields are left to the
    API's defaults.
  - Scribe v2 and v3: the mono request is the direct request field for field (Scribe v2 now also sends the
    three-letter language code and the six false flags). ch1 and ch2 get the request the channel runs sent through a
    LiteLLM gateway, as ElevenLabs received it: `model_id`, the two-letter `language_code` (`tl`, not `fil`),
    `temperature` 0, `seed` 0, `tag_audio_events` false, and no `diarize` (`separated_channels_request`).
  - Gemini 3.5 Transcribe and GPT-Transcribe send the approved benchmark locale on ASR bench v1 clips (Gemini
    `en-US`, `cmn-Hans-CN`, `fil-PH`; GPT `zh-cn`) and the bare language on clips marked `version = "v2"`, as the
    runs did. GPT-Transcribe sent `zh-cn` on v2 clips too.
  - Muse Voice Transcribe 1.0 links speakers across the windows of long mono clips with WeSpeaker embeddings
    (`speaker_stitching = "wespeaker-window-v1"`: samresnet100 ONNX checkpoint pinned by sha256, cosine above 0.5
    with a 0.05 margin, Hungarian assignment), on an L4 GPU (`DAI_ASR_I18N_MODAL_STACK=muse-stitch`). Windowing
    starts above 600 s. Long mono without stitching is refused.
  - Nemotron 3 Diarization runs as the leaderboard did: NeMo Speech cf724ac3 in its own image, bf16 weights and
    autocast, NeMo's postprocessing bypassed (binarized at 0.5), `chunk_left_context` 0, seed 42 with deterministic
    cuDNN, and the checkpoint checked by sha256. It was float32 with NeMo's default postprocessing, left context 1
    and NeMo 00278b0b.
- The Voxtral backend uploads 16-bit PCM WAV, as its `audio/wav` content type says and as the leaderboard
  runs did. It sent the release FLAC under that label. The samples are unchanged.
- Nemotron 3.5 Transcribe cleans a partial output kept at the token limit as the leaderboard did: the loop
  guardrail on the raw output, then tags removed. Complete outputs keep their order (tags, then the guardrail).
- Long-clip windowing (Granite, Nova Sonic, SOV, Muse) now gives the windows the leaderboard runs sent. The
  clip is mixed to mono and resampled to 16 kHz (soxr HQ, as `librosa.resample` does) before the cuts are
  planned, and each window is written from that audio; it was cut at the native rate and resampled per window.
  When no pause lies between 15 s and the window limit, the cut goes to the latest earlier pause; it was a cut
  mid-speech at the limit. Only continuous speech is still cut at the limit.
- `deploy/modal_run.py` no longer fails at container startup: it read `pyproject.toml`, which exists only on
  the machine that launches the run. Containers now take the package version and source hash from the image.
- Open-weight GPU runs on Modal start: the stack image now sets `DAI_ASR_I18N_MODAL_STACK`, so containers define
  the stack's shard function.
- The NeMo images (`parakeet`, `nemotron-asr`) build: the package's pinned scoring dependencies install after NeMo,
  whose `jiwer<4` pin conflicted with the package's `jiwer==4.0.0`.

## 2.2.0

Scores are not comparable with 2.1.0: the scoring policy changed (`dai-asr-i18n-offline-scoring-v5`). A run
directory written by an earlier version cannot be resumed; start a new one.

- Model transcripts are cleaned before text scoring, as the leaderboard does: each segment goes through a
  Python port of the leaderboard's transcript cleaner (tag, label, emphasis and unintelligible-marker
  removal, punctuation and dash spacing, and the Telugu, Chinese, Japanese, Thai, Arabic, Korean, Italian and
  French rules), then is normalized. WER, CER, SER and cpWER read the cleaned text; timing metrics and the
  stored output are unchanged. The port matches the TypeScript cleaner string for string on 1,932,077 segments
  (`tests/fixtures/cleaner-parity.json` pins 48 rule cases).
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
  measured on the DAI-ASR-I18N public split, times the clip's minutes and the speaker channels scored. Before, the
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
  before pooling, and `numerator_uncapped` keeps the raw error count. Edit counts are unchanged. A track is
  one model response: a physical channel, or the whole clip on mixed audio. A dual-channel score is the sum
  of its two capped channels.
- Voxtral's diarized transcript text is its speaker segments joined with spaces, as the leaderboard scores it.
  Its top-level `text` drops the space between segments, gluing two words into one. A Voxtral 3.0 separated
  channel has no segments; its top-level `text` is scored as returned.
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
