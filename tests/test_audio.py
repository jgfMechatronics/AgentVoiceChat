"""Tests for audio recording/playback helpers."""
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest


class TestPlayMp3:
    def test_calls_mpg123_with_path(self, tmp_path):
        test_file = tmp_path / "test.mp3"
        test_file.touch()

        with patch("audio.subprocess.run") as mock_run:
            from audio import play_mp3
            play_mp3(test_file)

        mock_run.assert_called_once_with(
            ["mpg123", "-q", str(test_file)],
            check=True,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    def test_passes_check_true(self, tmp_path):
        """check=True ensures CalledProcessError is raised if mpg123 fails."""
        test_file = tmp_path / "test.mp3"
        test_file.touch()

        with patch("audio.subprocess.run") as mock_run:
            from audio import play_mp3
            play_mp3(test_file)

        _, kwargs = mock_run.call_args
        assert kwargs.get("check") is True
