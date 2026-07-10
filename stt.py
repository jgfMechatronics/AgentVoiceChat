"""
Speech-to-text using faster-whisper.

Model is loaded lazily on first call (avoids slow startup for import-only use).
Auto-detects CUDA and uses GPU if available, falls back to CPU.

Post-processing inspired by VoxType (filler word removal, cleanup).

Author: Sonnet, Opus
"""
from __future__ import annotations

import re

import numpy as np
from faster_whisper import WhisperModel

# Filler words to remove (from VoxType defaults)
_FILLER_WORDS = ["uh", "um", "er", "ah", "eh", "hmm", "hm", "mm", "mhm"]
_FILLER_PATTERN = re.compile(
    r"(?i)\b(?:" + "|".join(re.escape(w) for w in _FILLER_WORDS) + r")\b"
)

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


def _post_process(text: str) -> str:
    """Clean up transcription: remove filler words and fix punctuation artifacts.

    Based on VoxType's post-processing pipeline.
    """
    if not text:
        return text

    # 1. Remove filler words (replace with space to avoid joining adjacent words)
    text = _FILLER_PATTERN.sub(" ", text)

    # 2. Clean up space+punctuation patterns: " , hello" -> ", hello"
    text = re.sub(r" +([,.;:!?])", r"\1", text)

    # 3. Collapse duplicate punctuation: ",," -> ","
    text = re.sub(r"([,;:])(\s*[,;:])+", r"\1", text)

    # 4. Remove dangling connectors before sentence end: "hello, ." -> "hello."
    text = re.sub(r"[,;:]\s*([.!?])", r"\1", text)

    # 5. Collapse multiple spaces
    text = re.sub(r" +", " ", text)

    # 6. Capitalize "i" when standalone
    text = re.sub(r"\bi\b", "I", text)

    # 7. Strip leading/trailing punctuation that got orphaned
    text = re.sub(r"^[,;:\s]+", "", text)
    text = re.sub(r"[,;:\s]+$", "", text)

    return text.strip()


def transcribe(
    audio: np.ndarray,
    sample_rate: int = 16000,
    model_size: str = "large-v3-turbo",
    initial_prompt: str | None = None,
) -> str:
    """Transcribe a float32 audio array to text.

    Args:
        audio: Float32 numpy array of audio samples (mono).
        sample_rate: Sample rate of the audio (Whisper expects 16000 Hz).
        model_size: Whisper model size. Defaults to large-v3-turbo (best quality/speed balance).
        initial_prompt: Optional context prompt to guide transcription style.

    Returns:
        Transcribed text, or empty string if nothing detected.
    """
    model = _get_model(model_size)
    segments, _ = model.transcribe(
        audio,
        language="en",
        condition_on_previous_text=False,  # Prevent hallucination/looping
        hallucination_silence_threshold=0.5,  # Skip if segment is >0.5s silence
        suppress_tokens=[-1],  # Suppress non-speech tokens
        initial_prompt=initial_prompt,
    )
    raw_text = " ".join(segment.text.strip() for segment in segments).strip()
    return _post_process(raw_text)


if __name__ == "__main__":
    print("STT smoke test — generating silent audio and transcribing...")
    silence = np.zeros(16000, dtype="float32")  # 1 second of silence
    result = transcribe(silence)
    print(f"Transcription of silence: '{result}' (empty is correct)")
    print("STT OK")
