"""
Speech-to-text using faster-whisper.

Model is loaded lazily on first call (avoids slow startup for import-only use).

Author: Sonnet
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

_model: WhisperModel | None = None


def _get_model(model_size: str) -> WhisperModel:
    global _model
    if _model is None:
        print(f"Loading Whisper model '{model_size}' (first run may download)...")
        _model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("Model ready.")
    return _model


def transcribe(audio: np.ndarray, sample_rate: int = 16000, model_size: str = "base") -> str:
    """Transcribe a float32 audio array to text.

    Args:
        audio: Float32 numpy array of audio samples (mono).
        sample_rate: Sample rate of the audio (Whisper expects 16000 Hz).
        model_size: Whisper model size (tiny/base/small/medium/large).

    Returns:
        Transcribed text, or empty string if nothing detected.
    """
    model = _get_model(model_size)
    segments, _ = model.transcribe(audio, language="en")
    return " ".join(segment.text.strip() for segment in segments).strip()


if __name__ == "__main__":
    # Smoke test: transcribe a short sine wave (expect near-empty output)
    import numpy as np

    print("STT smoke test — generating silent audio and transcribing...")
    silence = np.zeros(16000, dtype="float32")  # 1 second of silence
    result = transcribe(silence)
    print(f"Transcription of silence: '{result}' (empty is correct)")
    print("STT OK")
