"""
Audio recording and playback.

Recording: sounddevice (requires libportaudio2)
Playback: mpg123 subprocess (requires mpg123 package)

Setup on Ubuntu/Debian host:
    sudo apt install libportaudio2 mpg123

Author: Sonnet
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd


def record_until_enter(sample_rate: int = 16000) -> np.ndarray:
    """Record from the microphone until the user presses Enter.

    Returns a float32 numpy array (mono, at sample_rate Hz).
    Call once to block-until-enter starts recording, then the second
    enter press (inside this function) stops it.
    """
    print("🎤 Recording... (press Enter to stop)")
    frames: list[np.ndarray] = []
    active = threading.Event()
    active.set()

    def _callback(indata: np.ndarray, frame_count: int, time_info, status) -> None:
        if active.is_set():
            frames.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=_callback):
        input()  # blocks until Enter
        active.clear()

    if not frames:
        return np.zeros(0, dtype="float32")
    return np.concatenate(frames, axis=0).flatten()


def play_mp3(path: Path) -> None:
    """Play an MP3 file via mpg123.

    Blocks until playback is complete.
    Raises subprocess.CalledProcessError if mpg123 is not installed.
    """
    subprocess.run(["mpg123", "-q", str(path)], check=True)
