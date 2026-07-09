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
    # start_new_session=True detaches from terminal, preventing mpg123 keyboard capture
    subprocess.run(
        ["mpg123", "-q", str(path)],
        check=True,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )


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


def play_tone_listening_start() -> None:
    """Rising chirp: started listening for speech."""
    _play_tone(frequency=440, duration=0.06)
    _play_tone(frequency=660, duration=0.06)  # rising — "I'm listening"


def play_tone_listening_stop() -> None:
    """Falling blip: stopped listening, processing."""
    _play_tone(frequency=660, duration=0.05)
    _play_tone(frequency=440, duration=0.05)  # falling — "got it"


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


def play_tone_paused() -> None:
    """Descending three-note: entering paused state."""
    _play_tone(frequency=660, duration=0.08)
    _play_tone(frequency=550, duration=0.08)
    _play_tone(frequency=440, duration=0.12)  # descending — "going quiet"


def play_tone_resumed() -> None:
    """Ascending three-note: resuming from paused state."""
    _play_tone(frequency=440, duration=0.08)
    _play_tone(frequency=550, duration=0.08)
    _play_tone(frequency=660, duration=0.12)  # ascending — "waking up"


# ---------------------------------------------------------------------------
# VAD recording
# ---------------------------------------------------------------------------

def record_with_vad(
    sample_rate: int = 16000,
    silence_seconds: float = 4.0,
    energy_threshold: float = 0.01,
) -> np.ndarray:
    """Record until silence_seconds of quiet audio is detected (hands-free mode).

    Waits indefinitely for speech to begin, then ends after silence_seconds
    of audio below energy_threshold. The threshold must be above zero to
    avoid triggering on ambient noise.

    Args:
        sample_rate: Recording sample rate (Hz).
        silence_seconds: Seconds of silence required to stop recording.
        energy_threshold: RMS energy below which audio is considered silence.

    Returns:
        Float32 numpy array of recorded audio (mono), trailing silence trimmed.
    """
    chunk_duration = 0.1  # seconds per read chunk
    chunk_size = int(sample_rate * chunk_duration)
    silence_chunks_needed = int(silence_seconds / chunk_duration)

    frames: list[np.ndarray] = []
    silence_chunks = 0
    speech_started = False

    print(f"🎤 Listening... (speak now, {silence_seconds:.0f}s silence to stop)")

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
        while True:
            chunk, _ = stream.read(chunk_size)
            chunk = chunk.flatten()
            frames.append(chunk)

            rms = float(np.sqrt(np.mean(chunk ** 2)))

            if rms > energy_threshold:
                speech_started = True
                silence_chunks = 0
            elif speech_started:
                silence_chunks += 1
                if silence_chunks >= silence_chunks_needed:
                    break

    if not frames:
        return np.zeros(0, dtype="float32")

    result = np.concatenate(frames)
    # Trim trailing silence, keep a small buffer for context
    last_speech_sample = len(result) - (silence_chunks * chunk_size)
    buffer_samples = int(sample_rate * 0.3)
    return result[: last_speech_sample + buffer_samples]
