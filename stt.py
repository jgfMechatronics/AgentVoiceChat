"""
Speech-to-text using faster-whisper.

Model is loaded lazily on first call (avoids slow startup for import-only use).
Auto-detects CUDA and uses GPU if available, falls back to CPU.

Author: Sonnet
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

_model: WhisperModel | None = None


def _detect_device() -> tuple[str, str]:
    """Return (device, compute_type) for the best available hardware.

    Tries CUDA first with a probe load to verify libraries are present;
    falls back to CPU if CUDA is unavailable or libraries are missing.
    Returns:
        ("cuda", "float16") if GPU is usable, else ("cpu", "int8").
    """
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            # Probe: actually try allocating on CUDA to catch missing libs
            ctranslate2.StorageView([1], ctranslate2.DataType.int8, ctranslate2.Device.cuda)
            return "cuda", "float16"
    except Exception as e:
        print(f"⚠️  CUDA unavailable, falling back to CPU: {e}")
    return "cpu", "int8"


def _get_model(model_size: str) -> WhisperModel:
    global _model
    if _model is None:
        device, compute_type = _detect_device()
        print(f"Loading Whisper model '{model_size}' on {device} (first run may download)...")
        _model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("Model ready.")
    return _model


def transcribe(audio: np.ndarray, sample_rate: int = 16000, model_size: str = "large-v3-turbo") -> str:
    """Transcribe a float32 audio array to text.

    Args:
        audio: Float32 numpy array of audio samples (mono).
        sample_rate: Sample rate of the audio (Whisper expects 16000 Hz).
        model_size: Whisper model size. Defaults to large-v3-turbo (best quality/speed balance).

    Returns:
        Transcribed text, or empty string if nothing detected.
    """
    model = _get_model(model_size)
    segments, _ = model.transcribe(audio, language="en")
    return " ".join(segment.text.strip() for segment in segments).strip()


if __name__ == "__main__":
    print("STT smoke test — generating silent audio and transcribing...")
    silence = np.zeros(16000, dtype="float32")  # 1 second of silence
    result = transcribe(silence)
    print(f"Transcription of silence: '{result}' (empty is correct)")
    print("STT OK")
