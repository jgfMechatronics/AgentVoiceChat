"""Tests for STT transcription logic."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import stt


@pytest.fixture(autouse=True)
def reset_model_cache():
    """Ensure model cache is clear before each test."""
    original = stt._model
    stt._model = None
    yield
    stt._model = original


def _make_mock_model(segments: list[str]) -> MagicMock:
    """Build a mock WhisperModel whose transcribe() returns the given segment texts."""
    mock_model = MagicMock()
    mock_segments = [MagicMock(text=f" {t} ") for t in segments]  # whitespace like real Whisper
    mock_model.transcribe.return_value = (mock_segments, MagicMock())
    return mock_model


class TestTranscribe:
    def test_joins_segments_and_strips_whitespace(self):
        mock_model = _make_mock_model(["Hello", "world"])
        with patch("stt.WhisperModel", return_value=mock_model):
            result = stt.transcribe(np.zeros(16000, dtype="float32"))
        assert result == "Hello world"

    def test_single_segment(self):
        mock_model = _make_mock_model(["This is a test."])
        with patch("stt.WhisperModel", return_value=mock_model):
            result = stt.transcribe(np.zeros(16000, dtype="float32"))
        assert result == "This is a test."

    def test_empty_segments_returns_empty_string(self):
        mock_model = _make_mock_model([])
        with patch("stt.WhisperModel", return_value=mock_model):
            result = stt.transcribe(np.zeros(16000, dtype="float32"))
        assert result == ""

    def test_passes_audio_to_model(self):
        mock_model = _make_mock_model(["hi"])
        audio = np.ones(8000, dtype="float32")
        with patch("stt.WhisperModel", return_value=mock_model):
            stt.transcribe(audio)
        mock_model.transcribe.assert_called_once()
        call_args = mock_model.transcribe.call_args
        np.testing.assert_array_equal(call_args[0][0], audio)

    def test_model_loaded_once_and_cached(self):
        mock_model = _make_mock_model(["hi"])
        with patch("stt.WhisperModel", return_value=mock_model) as mock_cls:
            stt.transcribe(np.zeros(100, dtype="float32"))
            stt.transcribe(np.zeros(100, dtype="float32"))
        # WhisperModel constructor called exactly once despite two transcribe calls
        mock_cls.assert_called_once()

    def test_model_created_with_requested_size(self):
        mock_model = _make_mock_model([])
        with patch("stt.WhisperModel", return_value=mock_model) as mock_cls:
            stt.transcribe(np.zeros(100, dtype="float32"), model_size="small")
        mock_cls.assert_called_once_with("small", device="cpu", compute_type="int8")

    def test_passes_initial_prompt_to_model(self):
        mock_model = _make_mock_model(["hi"])
        with patch("stt.WhisperModel", return_value=mock_model):
            stt.transcribe(np.zeros(100, dtype="float32"), initial_prompt="Be concise.")
        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["initial_prompt"] == "Be concise."

    def test_sets_hallucination_prevention_params(self):
        mock_model = _make_mock_model(["hi"])
        with patch("stt.WhisperModel", return_value=mock_model):
            stt.transcribe(np.zeros(100, dtype="float32"))
        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs["condition_on_previous_text"] is False
        assert call_kwargs["hallucination_silence_threshold"] == 0.5
        assert call_kwargs["suppress_tokens"] == [-1]


class TestPostProcess:
    """Tests for the _post_process function."""

    def test_removes_filler_words(self):
        assert stt._post_process("Hello um world") == "Hello world"
        assert stt._post_process("uh I think so") == "I think so"
        assert stt._post_process("well hmm maybe") == "well maybe"

    def test_filler_removal_case_insensitive(self):
        assert stt._post_process("Hello UM world") == "Hello world"
        assert stt._post_process("UH okay") == "okay"

    def test_filler_not_removed_from_words(self):
        # "um" inside "umbrella" should NOT be removed
        assert stt._post_process("I have an umbrella") == "I have an umbrella"
        assert stt._post_process("summer is here") == "summer is here"

    def test_cleans_space_before_punctuation(self):
        assert stt._post_process("hello , world") == "hello, world"
        assert stt._post_process("wait . what") == "wait. what"

    def test_collapses_duplicate_punctuation(self):
        assert stt._post_process("hello,, world") == "hello, world"
        assert stt._post_process("ok;; sure") == "ok; sure"

    def test_removes_connector_before_sentence_end(self):
        assert stt._post_process("hello, .") == "hello."
        assert stt._post_process("ok, !") == "ok!"

    def test_collapses_multiple_spaces(self):
        assert stt._post_process("hello    world") == "hello world"

    def test_capitalizes_standalone_i(self):
        assert stt._post_process("i think i can") == "I think I can"
        assert stt._post_process("it is fine") == "it is fine"  # "i" in "it"/"is" not changed

    def test_handles_empty_string(self):
        assert stt._post_process("") == ""

    def test_combined_cleanup(self):
        # Filler word + punctuation cleanup + capitalize i
        assert stt._post_process("um , i think so") == "I think so"
        assert stt._post_process("uh hello ,, world .") == "hello, world."
