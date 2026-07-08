"""
VoiceChat configuration.

Author: Sonnet
"""
from dataclasses import dataclass, field


@dataclass
class VoiceChatConfig:
    """Runtime configuration for a VoiceChat session."""

    # Required
    agent_id: str

    # Letta
    letta_base_url: str = "http://localhost:8283"

    # Audio
    sample_rate: int = 16000  # Hz — Whisper expects 16kHz

    # STT
    whisper_model: str = "base"  # tiny/base/small/medium — base is good default

    # TTS — each agent picks their own voice
    # See: https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/voices/list
    voice: str = "en-GB-SoniaNeural"  # Sonnet's pick: measured, clear

    # Minimum audio length to bother transcribing (seconds)
    min_audio_seconds: float = 0.5
