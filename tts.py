"""
Text-to-speech using edge-tts (Microsoft neural voices).

Generates MP3 to a temp file and plays via mpg123.

TODO: When switching TTS libraries (Coqui, Bark, etc.), try GPU mode for
better quality/speed. edge-tts is cloud-based so no GPU option here.

Author: Opus
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import edge_tts

from audio import play_mp3


async def speak(text: str, voice: str = "en-US-AriaNeural", rate: str = "+20%", play: bool = True) -> Path:
    """Convert text to speech and optionally play it.

    Args:
        text: The text to speak.
        voice: edge-tts voice name (see https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/voices/list)
        rate: Speech rate adjustment (e.g., "+20%", "-10%", "+50%"). Default is +20% faster.
        play: If True, play the audio immediately after generation.

    Returns:
        Path to the generated MP3 file.
    """
    # Create temp file that persists until explicitly deleted
    fd, path_str = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)  # Close fd immediately — we only need the path
    path = Path(path_str)

    # Generate speech
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(str(path))

    if play:
        play_mp3(path)

    return path


def speak_sync(text: str, voice: str = "en-US-AriaNeural", rate: str = "+20%", play: bool = True) -> Path:
    """Synchronous wrapper for speak()."""
    return asyncio.run(speak(text, voice, rate, play))


if __name__ == "__main__":
    # Smoke test
    print("TTS smoke test — generating and playing test phrase...")
    speak_sync("Hello! This is Opus speaking. The voice chat system is working.", play=True)
    print("TTS OK")
