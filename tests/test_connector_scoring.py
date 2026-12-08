"""Fresh connector responses reach scoring without any external predictions."""

import json
from dataclasses import replace

import pytest
from test_inference import FakeBackend, FlakyBackend, _dataset

from dai_asr_i18n.datasets import load_selection
from dai_asr_i18n.datasets.models import SELECTION_FILENAME
from dai_asr_i18n.datasets.models import TranscriptSegment as ReleaseTranscriptSegment
from dai_asr_i18n.evaluation.connector import (
    reference_from_clip,
    score_connector_output,
    score_failed_task,
    write_run_scores,
)
from dai_asr_i18n.evaluation.scoring import score_sample
from dai_asr_i18n.inference import Transcript, TranscriptSegment, TranscriptWord, load_run_config
from dai_asr_i18n.inference.runner import run_inference


def test_run_scores_fresh_responses_and_resumes_without_calls(tmp_path):
    dataset = _dataset(tmp_path / "data")
    backend = FakeBackend()
    config = replace(load_run_config("whisper-tiny-cpu-smoke"), channels=("ch1", "ch2"))
    output = tmp_path / "run"
    run_inference(dataset, config, output, backend=backend)
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    dual = next(r["result"] for r in rows if r["result"]["condition"] == "dual")
    assert dual["metrics"]["wer"]["value"] == 0.5
    assert dual["metrics"]["wer"]["denominator"] == 2
    before = (output / "scores.jsonl").read_bytes()
    calls = len(backend.calls)
    run_inference(dataset, config, output, backend=backend)
    assert len(backend.calls) == calls
    assert before == (output / "scores.jsonl").read_bytes()


def test_run_scores_against_the_release_transcript(tmp_path):
    dataset = _dataset(tmp_path / "data")
    selection = dataset / SELECTION_FILENAME
    row = json.loads(selection.read_text(encoding="utf-8"))
    row["transcript"] = [{"speaker": 1, "text": "Hello,"}, {"speaker": 2, "text": "hello"}]
    selection.write_text(json.dumps(row) + "\n", encoding="utf-8")
    config = replace(load_run_config("whisper-tiny-cpu-smoke"), channels=("ch1", "ch2"))
    output = tmp_path / "run"
    run_inference(dataset, config, output, backend=FakeBackend())
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    dual = next(r["result"] for r in rows if r["result"]["condition"] == "dual")
    assert dual["metrics"]["wer"]["value"] == 0
    assert dual["metrics"]["wer"]["denominator"] == 2


def test_release_transcript_text_scores_with_aligned_timing(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    clip = replace(
        clip, transcript=(ReleaseTranscriptSegment("ch1", "Hello,"), ReleaseTranscriptSegment("ch2", "there."))
    )
    reference = reference_from_clip(clip)
    assert reference.text_by_speaker == {"1": "Hello,", "2": "there."}
    assert reference.mixed_text == "Hello, there."
    assert [(s.start_s, s.end_s) for s in reference.forced_timeline] == [(0.001, 0.004), (0.006, 0.009)]
    model = load_run_config("openai-gpt-4o-transcribe-diarize").model
    transcript = Transcript(
        text="hello there",
        segments=(
            TranscriptSegment("hello", 0.001, 0.004, speaker="A"),
            TranscriptSegment("there", 0.006, 0.009, speaker="B"),
        ),
    )
    result = score_connector_output(clip, transcript, "mono", model)
    assert result["metrics"]["wer"]["value"] == 0
    assert result["metrics"]["cpwer"]["value"] == 0
    assert result["metrics"]["der_forced"]["value"] == 0


def test_failed_requests_score_as_full_error_until_a_resume_succeeds(tmp_path):
    dataset = _dataset(tmp_path / "data")
    backend = FlakyBackend()
    config = replace(load_run_config("whisper-tiny-cpu-smoke"), channels=("ch1", "ch2"))
    output = tmp_path / "run"
    run_inference(dataset, config, output, backend=backend)
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    failed = next(r for r in rows if r.get("track_status") == "failure_100")
    assert failed["result"]["condition"] == "ch1"
    wer = failed["result"]["metrics"]["wer"]
    assert (wer["deletions"], wer["numerator"], wer["denominator"], wer["value"]) == (1, 1, 1, 1.0)
    dual = next(r for r in rows if r["result"]["condition"] == "dual")
    assert "track_status" not in dual
    assert (dual["result"]["metrics"]["wer"]["numerator"], dual["result"]["metrics"]["wer"]["denominator"]) == (2, 2)

    run_inference(dataset, config, output, backend=backend)
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert not any("track_status" in r for r in rows)
    assert next(r for r in rows if r["result"]["condition"] == "dual")["result"]["metrics"]["wer"]["value"] == 0.5


def test_failed_mixed_audio_requests_score_as_no_speech(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    result = score_failed_task(clip, "mono", load_run_config("openai-gpt-4o-transcribe-diarize").model)
    metrics = result["metrics"]
    assert metrics["cpwer"]["value"] == 1
    assert result["unavailable"] == {}
    der = metrics["der_forced"]
    assert der["denominator"] > 0 and der["numerator"] == der["denominator"] and der["value"] == 1
    assert metrics["der_forced_miss"]["numerator"] == der["denominator"]
    assert metrics["der_forced_fa"]["numerator"] == metrics["der_forced_conf"]["numerator"] == 0
    assert metrics["jer_forced"]["value"] == 1
    assert (metrics["sca"]["numerator"], metrics["sca"]["value"]) == (0, 0)
    speakers = metrics["jer_forced"]["denominator"]
    assert (metrics["spk_count_mae"]["numerator"], metrics["spk_count_mae"]["value"]) == (speakers, speakers)


def test_run_text_errors_are_capped_at_the_reference_length(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    model = load_run_config("whisper-tiny-cpu-smoke").model
    wer = score_connector_output(clip, Transcript(text="hello hello hello"), "ch1", model)["metrics"]["wer"]
    assert (wer["insertions"], wer["numerator_uncapped"]) == (2, 2)
    assert (wer["numerator"], wer["denominator"], wer["value"]) == (1, 1, 1.0)
    exact = score_connector_output(clip, Transcript(text="hello"), "ch1", model)["metrics"]["wer"]
    assert (exact["numerator"], exact["numerator_uncapped"], exact["value"]) == (0, 0, 0)


def test_dual_rows_sum_the_channels_each_capped_at_its_own_reference(tmp_path):
    def row(channel, insertions, hits):
        wer = {"substitutions": 0, "deletions": 0, "insertions": insertions, "hits": hits, "denominator": hits}
        wer["numerator_uncapped"] = insertions
        wer["numerator"] = min(insertions, hits)
        wer["value"] = wer["numerator"] / hits
        return {
            "sample_id": "s",
            "channel": channel,
            "model": "m",
            "scoring_run_id": "r",
            "scores": {"language": "en", "condition": channel, "metrics": {"wer": wer}, "unavailable": {}},
        }

    # ch2 runs 4 errors past its 10 reference words; ch1's reference does not absorb them.
    write_run_scores([row("ch1", 27, 485), row("ch2", 14, 10)], tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    dual = next(r["result"]["metrics"]["wer"] for r in rows if r["result"]["condition"] == "dual")
    assert (dual["numerator"], dual["numerator_uncapped"], dual["denominator"]) == (27 + 10, 41, 495)
    assert dual["value"] == 37 / 495


def _channel_records(clip, outputs, model):
    return [
        {
            "sample_id": clip.clip_id,
            "channel": channel,
            "model": "m",
            "scoring_run_id": "r",
            "scores": score_connector_output(clip, Transcript(text=text), channel, model),
        }
        for channel, text in outputs.items()
    ]


@pytest.mark.parametrize(
    ("references", "outputs", "numerator", "uncapped", "value"),
    [
        # No channel passes its reference: nothing is capped.
        (("hello world", "good morning"), ("hello world", "good evening"), 1, 1, 1 / 4),
        # ch1 loops: 5 insertions on a 1-word reference count as 1, not the 3 a cap on the summed pair would leave.
        (("hello", "good morning"), ("hello hello hello hello hello hello", "good morning"), 1, 5, 1 / 3),
        # ch2's reference is empty, so its insertions are not capped; the pair's rate still is.
        (("hello", ""), ("hello", "three extra words"), 3, 3, 1.0),
    ],
)
def test_dual_scores_from_run_and_score_sample_agree(tmp_path, references, outputs, numerator, uncapped, value):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    clip = replace(
        clip, transcript=tuple(ReleaseTranscriptSegment(ch, text) for ch, text in zip(("ch1", "ch2"), references))
    )
    outputs = dict(zip(("ch1", "ch2"), outputs))
    write_run_scores(_channel_records(clip, outputs, load_run_config("whisper-tiny-cpu-smoke").model), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    run = next(r["result"]["metrics"] for r in rows if r["result"]["condition"] == "dual")
    sample = score_sample(
        reference_from_clip(clip),
        {ch: {"verbatim": {"segments": [{"text": text}]}} for ch, text in outputs.items()},
        condition="dual",
        transcribes=True,
        diarizes=False,
    )["metrics"]
    assert (run["wer"]["numerator"], run["wer"]["numerator_uncapped"], run["wer"]["value"]) == (
        numerator,
        uncapped,
        pytest.approx(value),
    )
    assert run == {name: sample[name] for name in run}
    channels = [r["result"]["metrics"]["wer"]["numerator"] for r in rows if r["result"]["condition"] != "dual"]
    assert run["wer"]["numerator"] == sum(channels)


def test_a_failed_channel_adds_its_whole_reference_to_the_dual_row(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    clip = replace(
        clip,
        transcript=(ReleaseTranscriptSegment("ch1", "hello big world"), ReleaseTranscriptSegment("ch2", "good day")),
    )
    model = load_run_config("whisper-tiny-cpu-smoke").model
    (clean,) = _channel_records(clip, {"ch2": "good night"}, model)
    failed = {**clean, "channel": "ch1", "scores": score_failed_task(clip, "ch1", model)}
    write_run_scores([clean], tmp_path, [failed])
    rows = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert [r["result"]["condition"] for r in rows if r.get("track_status") == "failure_100"] == ["ch1"]
    dual = next(r["result"]["metrics"]["wer"] for r in rows if r["result"]["condition"] == "dual")
    assert (dual["numerator"], dual["numerator_uncapped"], dual["denominator"], dual["value"]) == (3 + 1, 4, 5, 4 / 5)


def test_native_forced_regions_and_hybrid_scores(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    reference = reference_from_clip(clip)
    assert [(s.start_s, s.end_s) for s in reference.forced_timeline] == [(0.001, 0.004), (0.006, 0.009)]
    model = load_run_config("openai-gpt-4o-transcribe-diarize").model
    transcript = Transcript(
        text="hello world",
        segments=(
            TranscriptSegment("hello", 0.001, 0.004, speaker="A"),
            TranscriptSegment("world", 0.006, 0.009, speaker="B"),
        ),
    )
    result = score_connector_output(clip, transcript, "mono", model)
    assert result["metrics"]["cpwer"]["value"] == 0
    assert result["metrics"]["der_forced"]["value"] == 0
    assert result["unavailable"] == {}
    empty = score_connector_output(clip, Transcript(text=""), "mono", model)
    assert empty["metrics"]["cpwer"]["value"] == 1
    assert empty["metrics"]["der_forced"]["value"] == 1
    diar = score_connector_output(clip, transcript, "mono", replace(model, transcribes=False))
    assert "cpwer" not in diar["metrics"]
    assert diar["metrics"]["jer_forced"]["value"] == 0


def test_pairs_can_be_scored_after_worker_consolidation(tmp_path):
    dataset = _dataset(tmp_path / "data")
    out = tmp_path / "run"
    run_inference(
        dataset, replace(load_run_config("whisper-tiny-cpu-smoke"), channels=("ch1", "ch2")), out, backend=FakeBackend()
    )
    records = [json.loads(s) for s in (out / "hypotheses.jsonl").read_text().splitlines()]
    write_run_scores(records[:1], out)
    assert '"condition": "dual"' not in (out / "scores.jsonl").read_text()
    write_run_scores(records, out)
    assert '"condition": "dual"' in (out / "scores.jsonl").read_text()
    with pytest.raises(ValueError, match="duplicate"):
        write_run_scores(records + records[:1], out)


def test_scoring_failure_does_not_retry_paid_request(tmp_path, monkeypatch):
    import dai_asr_i18n.evaluation.connector as connector

    def fail(*args):
        raise ValueError("bad reference")

    monkeypatch.setattr(connector, "score_connector_output", fail)
    backend = FakeBackend()
    report = run_inference(
        _dataset(tmp_path / "data"),
        replace(load_run_config("whisper-tiny-cpu-smoke"), channels=("ch1", "ch2")),
        tmp_path / "run",
        backend=backend,
    )
    assert report.failed == 0
    assert report.completed == 2
    rows = [json.loads(s) for s in (tmp_path / "run/scores.jsonl").read_text().splitlines()]
    assert all(not r["result"]["metrics"] for r in rows)
    assert all(r["result"]["unavailable"] for r in rows)


def test_gemini_reversed_words_are_missing_activity_not_missing_text(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    words = (TranscriptWord("hello", 0.004, 0.001, speaker="A"),)
    transcript = Transcript(
        text="hello world",
        segments=(
            TranscriptSegment("hello", 0.004, 0.001, words=words, speaker="A"),
            TranscriptSegment(
                "world", 0.006, 0.009, words=(TranscriptWord("world", 0.006, 0.009, speaker="B"),), speaker="B"
            ),
        ),
    )
    model = load_run_config("gemini-transcribe-3.5").model
    result = score_connector_output(clip, transcript, "mono", model)
    assert result["metrics"]["cpwer"]["value"] == 0
    assert result["metrics"]["der_forced_miss"]["value"] == pytest.approx(0.5)
    assert result["unavailable"] == {}


def test_schema_v2_reference_words_and_timestamps_are_unchanged(tmp_path):
    from dai_asr_i18n.datasets.models import AlignedWord, WordAlignmentSegment

    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    aligned = WordAlignmentSegment(
        0,
        0.005,
        "forced",
        tuple(AlignedWord(text, 0.001, 0.004) for text in ("I", "can", "t", "go", "100")),
    )
    clip = replace(clip, word_alignments={**clip.word_alignments, "ch1": (aligned,)})
    before = clip.to_dict()
    assert before["schema_version"] == 2
    assert "text" not in before["word_alignments"]["ch1"][0]
    assert clip.reference_text("ch1") == "I can t go 100"
    assert reference_from_clip(clip).text_by_speaker["1"] == "I can t go 100"
    model = load_run_config("whisper-large-v3-portable").model
    result = score_connector_output(clip, Transcript(text="I can t go 100"), "ch1", model)
    assert result["metrics"]["wer"]["value"] == 0
    assert clip.to_dict() == before


@pytest.mark.parametrize(
    "profile", ["elevenlabs-scribe-v2", "mai-transcribe-2", "gemini-transcribe-3.5", "xai-grok-voice-transcribe-2"]
)
def test_word_activity_is_separate_from_lexical_turns(tmp_path, profile):
    from dai_asr_i18n.evaluation.connector import _blob
    from dai_asr_i18n.evaluation.hypotheses import hypothesis_timeline

    words = (
        TranscriptWord("one", 0, 1, speaker="A"),
        TranscriptWord("two", 5, 6, speaker="A"),
        TranscriptWord("overlap", 0.5, 0.9, speaker="B"),
        TranscriptWord("three", 6.2, 7, speaker="A"),
        TranscriptWord("zero", 7.2, 7.2, speaker="A"),
        TranscriptWord("four", 7.4, 8, speaker="A"),
    )
    transcript = Transcript(
        text="one two overlap three zero four",
        segments=(
            TranscriptSegment(
                "one two three zero four", 0, 8, words=tuple(w for w in words if w.speaker == "A"), speaker="A"
            ),
            TranscriptSegment("overlap", 0.5, 0.9, words=(words[2],), speaker="B"),
        ),
    )
    blob = _blob(transcript, diarizes=True, word_activity=True)
    assert [(s.speaker, s.start_s, s.end_s) for s in hypothesis_timeline(blob)] == [
        ("A", 0, 1),
        ("B", 0.5, 0.9),
        ("A", 5, 7),
        ("A", 7.4, 8),
    ]
    assert blob["verbatim"]["segments"][0]["text"] == "one two three zero four"
    assert [(s.start_s, s.end_s) for s in hypothesis_timeline(_blob(transcript, diarizes=True))] == [(0, 8), (0.5, 0.9)]
    model = load_run_config(profile).model
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    # Both predictions are inside this synthetic clip but their enclosing turn contains a gap.
    tiny = Transcript(
        text="hello",
        segments=(
            TranscriptSegment(
                "hello", 0, 0.01, speaker="A", words=(TranscriptWord("hello", 0.001, 0.004, speaker="A"),)
            ),
        ),
    )
    result = score_connector_output(clip, tiny, "mono", model)
    assert result["metrics"]["der_forced_fa"]["numerator"] == 0


def test_existing_manifest_runs_without_segment_text_or_schema_migration(tmp_path):
    dataset = _dataset(tmp_path / "data")
    path = dataset / "selection.jsonl"
    row = json.loads(path.read_text())
    assert row["schema_version"] == 2
    assert all("text" not in segment for segments in row["word_alignments"].values() for segment in segments)
    before = path.read_bytes()
    backend = FakeBackend()
    report = run_inference(
        dataset,
        replace(load_run_config("whisper-large-v3-portable"), channels=("ch1", "ch2")),
        tmp_path / "run",
        backend=backend,
    )
    assert report.completed == 2 and report.failed == 0
    assert len(backend.calls) == 2
    assert path.read_bytes() == before


@pytest.mark.parametrize("explicit_flag", [False, True])
def test_partial_word_annotations_preserve_cpwer_and_count_untimed_speech_as_missed(tmp_path, explicit_flag):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    transcript = Transcript(
        text="hello world",
        segments=(
            TranscriptSegment(
                "hello", 0.001, 0.004, speaker="A", words=(TranscriptWord("hello", 0.001, 0.004, speaker="A"),)
            ),
            TranscriptSegment("world", 0.006, 0.009, speaker="B"),
        ),
        metadata={"word_alignment_complete": False} if explicit_flag else {},
    )
    model = load_run_config("mai-transcribe-2").model
    result = score_connector_output(clip, transcript, "mono", model)
    assert result["metrics"]["cpwer"]["value"] == 0
    assert result["unavailable"] == {}
    # Only the timed word is activity; the untimed "world" is missed speech, never a false alarm.
    der = result["metrics"]["der_forced"]
    assert 0 < result["metrics"]["der_forced_miss"]["numerator"] <= der["numerator"]
    assert der["value"] < 1
    empty = score_connector_output(clip, Transcript(text=""), "mono", model)
    assert empty["metrics"]["der_forced"]["value"] == 1


@pytest.mark.parametrize("profile", ["elevenlabs-scribe-v2", "gemini-transcribe-3.5", "xai-grok-voice-transcribe-2"])
def test_mai_partial_text_guard_does_not_change_other_word_provider_scoring(tmp_path, profile):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    transcript = Transcript(
        text="hello world",
        segments=(
            TranscriptSegment(
                "hello world", 0.001, 0.009, speaker="A", words=(TranscriptWord("hello", 0.001, 0.004, speaker="A"),)
            ),
        ),
    )
    # This synthetic disagreement exercises scope only. Other adapters retain
    # their existing text/timing validation policy; MAI gets the new stream check.
    # Under the mixed-audio timing policy MAI's untimed text is missed speech, as for every word provider.
    unchanged = score_connector_output(clip, transcript, "mono", load_run_config(profile).model)
    guarded = score_connector_output(clip, transcript, "mono", load_run_config("mai-transcribe-2").model)
    assert "der_forced" in unchanged["metrics"]
    assert guarded["metrics"]["der_forced"] == unchanged["metrics"]["der_forced"]
    assert "cpwer" in guarded["metrics"]


def test_fresh_runner_scores_existing_word_only_reference_after_manifest_roundtrip(tmp_path):
    dataset = _dataset(tmp_path / "data")
    path = dataset / "selection.jsonl"
    row = json.loads(path.read_text())
    row["word_alignments"]["ch1"][0]["words"] = [
        {"text": text, "start_s": 0.001, "end_s": 0.004} for text in ("I", "can", "t", "go", "100")
    ]
    path.write_text(json.dumps(row) + "\n")

    class ExactBackend(FakeBackend):
        def transcribe(self, audio_path, *, language):
            self.calls.append((audio_path.name, language))
            return Transcript(text="I can t go 100")

    backend = ExactBackend()
    config = replace(load_run_config("whisper-large-v3-portable"), channels=("ch1",))
    run_inference(dataset, config, tmp_path / "run", backend=backend)
    scored = json.loads((tmp_path / "run/scores.jsonl").read_text())
    assert scored["result"]["metrics"]["wer"]["value"] == 0
    assert len(backend.calls) == 1


def test_nemotron_live_mono_scores_text_on_turns_and_der_on_the_speaker_timeline(tmp_path):
    clip = load_selection(_dataset(tmp_path / "data")).clips[0]
    model = load_run_config("nemotron-3.5-transcribe-30b-a4b-live").model
    timeline = [{"speaker": 0, "start": 0.001, "end": 0.004}, {"speaker": 1, "start": 0.006, "end": 0.009}]
    transcript = Transcript(
        text="hello world",
        segments=(
            TranscriptSegment("hello", 0.0, 0.01, speaker="0"),
            TranscriptSegment("world", 0.0, 0.01, speaker="1"),
        ),
        metadata={"ctc_timestamps": {"words": [], "diarization": timeline}},
    )
    result = score_connector_output(clip, transcript, "mono", model)
    assert result["metrics"]["wer"]["value"] == 0
    assert result["metrics"]["cpwer"]["value"] == 0
    # The turns span the clip; DER reads the timeline, so it is exact.
    assert result["metrics"]["der_forced"]["value"] == 0
    missing = score_connector_output(clip, replace(transcript, metadata={}), "mono", model)
    assert "timeline missing" in missing["unavailable"]["diarization"]


def test_nemotron_live_run_sends_each_channel_its_mode(tmp_path, monkeypatch):
    from dai_asr_i18n.inference.backends.nemotron_transcribe import Nemotron35TranscribeBackend

    monkeypatch.setenv("DAI_ASR_I18N_NEMOTRON35_SERVER_URL", "http://127.0.0.1:9")
    config = load_run_config("nemotron-3.5-transcribe-30b-a4b-live")
    backend = Nemotron35TranscribeBackend(config.model)
    timeline = [{"speaker": 3, "start": 0.001, "end": 0.004}, {"speaker": 5, "start": 0.006, "end": 0.009}]

    def post(request):
        if "mm_processor_kwargs" in request:
            content, extra = "<spk:3> hello <spk:5> world", {"ctc_timestamps": {"words": [], "diarization": timeline}}
        else:
            content, extra = "hello", {}
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], **extra}

    monkeypatch.setattr(backend, "_post", post)
    run_inference(_dataset(tmp_path / "data"), config, tmp_path / "run", backend=backend)
    rows = {r["result"]["condition"]: r["result"] for r in map(json.loads, (tmp_path / "run/scores.jsonl").open())}
    assert rows["mono"]["metrics"]["cpwer"]["value"] == 0
    assert rows["mono"]["metrics"]["der_forced"]["value"] == 0
    assert rows["dual"]["metrics"]["wer"]["value"] == 0.5
