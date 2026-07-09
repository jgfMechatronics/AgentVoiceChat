"""
Audio recording, playback, and feedback tones.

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


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_until_enter(sample_rate: int = 16000) -> np.ndarray:
    """Record from the microphone until the user presses Enter.

    Returns a float32 numpy array (mono, at sample_rate Hz).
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


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------

def play_mp3(path: Path) -> None:
    """Play an MP3 file via mpg123.

    Blocks until playback is complete.
    Raises subprocess.CalledProcessError if mpg123 is not installed.
    """
    subprocess.run(["mpg123", "-q", str(path)], check=True)


# ---------------------------------------------------------------------------
# Feedback tones
# ---------------------------------------------------------------------------

_TONE_SAMPLE_RATE = 44100


def _play_tone(frequency: float, duration: float, volume: float = 0.25) -> None:
    """Generate and play a sine wave tone. Blocks until complete."""
    t = np.linspace(0, duration, int(_TONE_SAMPLE_RATE * duration), endpoint=False)
    tone = (np.sin(2 * np.pi * frequency * t) * volume).astype(np.float32)

    # Fade in/out to avoid clicks
    fade = min(int(_TONE_SAMPLE_RATE * 0.01), len(tone) // 4)
    tone[:fade] *= np.linspace(0, 1, fade)
    tone[-fade:] *= np.linspace(1, 0, fade)

    sd.play(tone, samplerate=_TONE_SAMPLE_RATE)
    sd.wait()


def play_tone_transcribed() -> None:
    """Short ping: transcription complete, sending to agent."""
    _play_tone(frequency=880, duration=0.08)  # A5 — clean "done" signal


def play_tone_synthesizing() -> None:
    """Soft lower note: agent responded, synthesizing speech."""
    _play_tone(frequency=660, duration=0.06, volume=0.15)  # E5 — quiet "working"


def play_tone_speaking() -> None:
    """Two-pulse rising chirp: speech about to start playing."""
    _play_tone(frequency=880, duration=0.05)
    _play_tone(frequency=1100, duration=0.07)  # rising — "here it comes"
