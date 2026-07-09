"""
Tests for tts.py

Author: Opus
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestSpeak:
    """Tests for the speak() function."""

    @pytest.fixture
    def mock_edge_tts(self):
        """Mock edge_tts.Communicate."""
        with patch("tts.edge_tts") as mock:
            mock_communicate = AsyncMock()
            mock.Communicate.return_value = mock_communicate
            yield mock

    @pytest.fixture
    def mock_play_mp3(self):
        """Mock audio.play_mp3."""
        with patch("tts.play_mp3") as mock:
            yield mock

    @pytest.fixture
    def mock_tempfile(self):
        """Mock tempfile.mkstemp."""
        with patch("tts.tempfile.mkstemp") as mock:
            mock.return_value = (999, "/tmp/test_audio.mp3")
            yield mock

    @pytest.fixture
    def mock_os_close(self):
        """Mock os.close."""
        with patch("tts.os.close") as mock:
            yield mock

    async def test_creates_temp_file_with_mp3_suffix(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=False)
        mock_tempfile.assert_called_once_with(suffix=".mp3")

    async def test_closes_file_descriptor_immediately(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=False)
        mock_os_close.assert_called_once_with(999)

    async def test_creates_communicate_with_text_voice_and_rate(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello world", voice="en-GB-SoniaNeural", rate="+30%", play=False)
        mock_edge_tts.Communicate.assert_called_once_with("Hello world", "en-GB-SoniaNeural", rate="+30%")

    async def test_saves_to_temp_path(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=False)
        mock_edge_tts.Communicate.return_value.save.assert_called_once_with("/tmp/test_audio.mp3")

    async def test_plays_audio_when_play_is_true(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=True)
        mock_play_mp3.assert_called_once_with(Path("/tmp/test_audio.mp3"))

    async def test_does_not_play_when_play_is_false(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=False)
        mock_play_mp3.assert_not_called()

    async def test_returns_path_to_mp3(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        result = await speak("Hello", play=False)
        assert result == Path("/tmp/test_audio.mp3")

    async def test_defaults_voice_aria_and_rate_plus_20(
        self, mock_edge_tts, mock_play_mp3, mock_tempfile, mock_os_close
    ):
        from tts import speak

        await speak("Hello", play=False)
        mock_edge_tts.Communicate.assert_called_once_with("Hello", "en-US-AriaNeural", rate="+20%")


class TestSpeakSync:
    """Tests for speak_sync() wrapper."""

    def test_calls_speak_via_asyncio_run(self):
        with patch("tts.asyncio.run") as mock_run:
            mock_run.return_value = Path("/tmp/test.mp3")
            from tts import speak_sync

            result = speak_sync("Hello", voice="test-voice", play=False)

            assert result == Path("/tmp/test.mp3")
            mock_run.assert_called_once()
