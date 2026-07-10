"""VibeVoice TTS engine for voice chat.

Replaces edge-tts with VibeVoice Realtime-0.5B for better expressiveness
and lower latency. Model loaded once at init, reused for all generations.

Authors: Opus, Sonnet
"""
from __future__ import annotations

import asyncio
import copy
import subprocess
import tempfile
from typing import TYPE_CHECKING, Optional

import numpy as np
import soundfile as sf

# Type hints only — actual imports are lazy
if TYPE_CHECKING:
    import torch as torch_type

# Module-level references populated by lazy import
VibeVoiceStreamingForConditionalGenerationInference = None
VibeVoiceStreamingProcessor = None
torch = None


def _lazy_import():
    """Import heavy dependencies lazily (torch, vibevoice)."""
    global torch, VibeVoiceStreamingForConditionalGenerationInference, VibeVoiceStreamingProcessor

    if torch is None:
        import torch as _torch

        torch = _torch

    if VibeVoiceStreamingForConditionalGenerationInference is None:
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference as _Model,
        )
        from vibevoice.processor.vibevoice_streaming_processor import (
            VibeVoiceStreamingProcessor as _Processor,
        )

        VibeVoiceStreamingForConditionalGenerationInference = _Model
        VibeVoiceStreamingProcessor = _Processor


class VibeVoiceTTSEngine:
    """VibeVoice Realtime-0.5B TTS engine.

    Loads model and processor once at init. Call speak() for each utterance.
    """

    SAMPLE_RATE = 24000  # VibeVoice outputs 24kHz audio

    def __init__(
        self,
        model_path: str = "microsoft/VibeVoice-Realtime-0.5B",
        voice_path: Optional[str] = None,
        device: str = "cuda",
    ):
        """Initialize the VibeVoice engine.

        Args:
            model_path: HuggingFace model ID or local path.
            voice_path: Path to voice .pt file. If None, uses bundled default.
            device: Target device ('cuda', 'mps', or 'cpu').
        """
        _lazy_import()

        self.device = device

        # Device-specific dtype and attention implementation
        if device == "cuda":
            dtype = torch.bfloat16
            attn_impl = "sdpa"  # Skip flash_attention_2 — avoids compilation
        else:  # mps, cpu
            dtype = torch.float32
            attn_impl = "sdpa"

        print(f"[TTS] Loading VibeVoice model... (device={device}, dtype={dtype})")

        # Load processor
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)

        # Load model with device-specific handling
        if device == "mps":
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path,
                torch_dtype=dtype,
                attn_implementation=attn_impl,
                device_map=None,
            )
            self.model.to("mps")
        else:
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map=device,
                attn_implementation=attn_impl,
            )

        self.model.eval()
        self.model.set_ddpm_inference_steps(num_steps=5)

        # Load voice prompt
        if voice_path is None:
            import os

            voice_path = os.path.join(os.path.dirname(__file__), "voices", "en-Emma_woman.pt")

        print(f"[TTS] Loading voice: {voice_path}")
        self.voice_prompt = torch.load(voice_path, map_location=device, weights_only=False)

        print("[TTS] Ready")

    def _generate_sync(self, text: str) -> np.ndarray:
        """Generate audio synchronously.

        Args:
            text: Text to synthesize.

        Returns:
            Float32 numpy array at 24kHz sample rate.
        """
        # Process input
        inputs = self.processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=self.voice_prompt,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        # Move tensors to device
        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(self.device)

        # Generate audio
        outputs = self.model.generate(
            **inputs,
            cfg_scale=1.5,
            tokenizer=self.processor.tokenizer,
            generation_config={"do_sample": False},
            all_prefilled_outputs=copy.deepcopy(self.voice_prompt),
        )

        # Convert to numpy (squeeze batch dimension for mono playback)
        audio = outputs.speech_outputs[0]
        return audio.cpu().float().numpy().squeeze()

    async def speak(self, text: str, play: bool = True) -> np.ndarray:
        """Generate and optionally play audio.

        Args:
            text: Text to synthesize.
            play: If True, play the audio via sounddevice.

        Returns:
            Float32 numpy array at 24kHz sample rate.
        """
        audio = await asyncio.to_thread(self._generate_sync, text)

        if play:
            # Save to temp file and play via paplay (thread-safe)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, audio, self.SAMPLE_RATE)
                subprocess.run(
                    ["paplay", f.name],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )

        return audio


# ---------------------------------------------------------------------------
# Module-level interface (backward compat)
# ---------------------------------------------------------------------------

_engine: Optional[VibeVoiceTTSEngine] = None


def init_engine(**kwargs) -> VibeVoiceTTSEngine:
    """Initialize the global TTS engine.

    Args:
        **kwargs: Passed to VibeVoiceTTSEngine.__init__().

    Returns:
        The initialized engine.
    """
    global _engine
    _engine = VibeVoiceTTSEngine(**kwargs)
    return _engine


async def speak(
    text: str,
    voice: Optional[str] = None,  # Ignored — kept for Edge TTS compat
    rate: Optional[str] = None,   # Ignored — kept for Edge TTS compat
    play: bool = True,
) -> np.ndarray:
    """Speak text using the global engine.

    Args:
        text: Text to synthesize.
        voice: Ignored (Edge TTS compat).
        rate: Ignored (Edge TTS compat).
        play: If True, play the audio.

    Returns:
        Float32 numpy array at 24kHz sample rate.
    """
    global _engine
    if _engine is None:
        _engine = VibeVoiceTTSEngine()
    return await _engine.speak(text, play=play)
