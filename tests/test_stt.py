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
