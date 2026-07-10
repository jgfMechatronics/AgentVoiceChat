"""
VoiceChat - Voice interface for Letta agents.

Press Enter to start recording, Enter again to stop.
Your speech is transcribed, sent to the agent, and the response is spoken back.

Authors: Opus & Sonnet
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time

from config import VoiceChatConfig
from audio import record_until_enter
from stt import transcribe
from tts_vibevoice import speak, init_engine as init_tts
from agent.letta import LettaAdapter

# Audio feedback tones — gracefully degrade if not implemented yet
try:
    from audio import (
        play_tone_listening_start,
        play_tone_listening_stop,
        play_tone_transcribed,
        play_tone_synthesizing,
        play_tone_speaking,
        play_tone_paused,
        play_tone_resumed,
    )
    TONES_AVAILABLE = True
except ImportError:
    TONES_AVAILABLE = False

# Keyboard listener for pause hotkey — gracefully degrade if pynput not available
try:
    from pynput import keyboard as pynput_keyboard
    HOTKEY_AVAILABLE = True
except ImportError:
    HOTKEY_AVAILABLE = False

# VAD recording — gracefully degrade if not implemented yet
try:
    from audio import record_with_vad
    VAD_AVAILABLE = True
except ImportError:
    VAD_AVAILABLE = False

# Default speech rate - +20% faster than normal for better conversational flow
# VibeVoice doesn't use rate adjustment (Edge TTS legacy)

# Pause hotkey (Space — mpg123 keyboard disabled via stdin=/dev/null)
PAUSE_KEY = pynput_keyboard.Key.space if HOTKEY_AVAILABLE else None


class PauseController:
    """Manages pause state with keyboard listener."""

    def __init__(self):
        self._paused = threading.Event()
        self._listener = None

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    def toggle(self) -> bool:
        """Toggle pause state. Returns new paused state."""
        if self._paused.is_set():
            self._paused.clear()
            return False
        else:
            self._paused.set()
            return True

    def wait_if_paused(self) -> None:
        """Block until unpaused. Returns immediately if not paused."""
        while self._paused.is_set():
            time.sleep(0.1)

    def start_listener(self) -> None:
        """Start background keyboard listener for pause hotkey."""
        if not HOTKEY_AVAILABLE:
            return

        def on_press(key):
            if key == PAUSE_KEY:
                now_paused = self.toggle()
                if now_paused:
                    print("\n⏸️  PAUSED (press Space to resume)")
                else:
                    print("▶️  RESUMED")
                # NOTE: Tones moved to main loop to avoid sounddevice threading issues

        self._listener = pynput_keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()

    def stop_listener(self) -> None:
        """Stop the keyboard listener."""
        if self._listener:
            self._listener.stop()



# Preamble sent to agent on voice chat connect
VOICE_CHAT_PREAMBLE = (
    "Voice chat connected. Please keep responses conversational — "
    "no code blocks, no markdown. Plain text and emojis are fine."
)

# Tag prepended to all voice chat messages so agent knows the modality
VOICE_CHAT_TAG = "[VoiceChat]"


async def voice_chat_loop(
    config: VoiceChatConfig,
    rate: str | None = None,  # Unused — kept for compat
    use_vad: bool = False,
    vad_silence_seconds: float = 4.0,
) -> None:
    """Main voice chat loop."""
    backend = LettaAdapter(config.letta_base_url)
    pause_ctrl = PauseController()

    print("\n" + "=" * 50)
    print("VoiceChat - Voice interface for Letta agents")
    print("=" * 50)
    print(f"Agent ID: {config.agent_id}")
    print(f"Voice: {config.voice}")
    print(f"Whisper model: {config.whisper_model}")
    if HOTKEY_AVAILABLE:
        print("Pause hotkey: Space")
    print("=" * 50)

    # Start keyboard listener for pause hotkey
    pause_ctrl.start_listener()

    # Send preamble to agent (one-time on connect)
    print("📡 Connecting to agent...")
    try:
        preamble_response = await backend.send_message(
            config.agent_id,
            f"{VOICE_CHAT_TAG}\n{VOICE_CHAT_PREAMBLE}"
        )
        print(f"💬 Agent: {preamble_response}")
        await speak(preamble_response, config.voice, rate)
    except Exception as e:
        print(f"⚠️  Preamble failed: {e}")
        # Continue anyway — preamble is nice-to-have

    if use_vad:
        print(f"\n🎤 VAD MODE: Speak freely, {vad_silence_seconds}s silence ends recording.")
    else:
        print("\nPress Enter to start recording, Enter again to stop.")
    print("Say 'quit' or 'exit' to end the session.")
    print("Ctrl+C to force quit.\n")

    was_paused = False
    while True:
        try:
            # Check if paused before starting to listen
            if pause_ctrl.is_paused:
                if not was_paused and TONES_AVAILABLE:
                    play_tone_paused()
                was_paused = True
                pause_ctrl.wait_if_paused()
                # Just resumed
                if TONES_AVAILABLE:
                    play_tone_resumed()
            was_paused = False

            if use_vad:
                # VAD mode: hands-free, auto-detect speech end
                if TONES_AVAILABLE:
                    play_tone_listening_start()
                print("🎙️  Listening... (speak, then pause to send)")
                audio = record_with_vad(
                    sample_rate=config.sample_rate,
                    silence_seconds=vad_silence_seconds,
                )
                if TONES_AVAILABLE:
                    play_tone_listening_stop()
            else:
                # Push-to-talk mode: Enter to start/stop
                input("🎙️  [Press Enter to start recording]")
                if TONES_AVAILABLE:
                    play_tone_listening_start()
                audio = record_until_enter(config.sample_rate)
                if TONES_AVAILABLE:
                    play_tone_listening_stop()

            # Check if we got enough audio
            duration = len(audio) / config.sample_rate
            if duration < config.min_audio_seconds:
                print(f"⚠️  Recording too short ({duration:.1f}s), skipping...")
                continue

            # Transcribe
            print("🔄 Transcribing...")
            text = transcribe(audio, config.sample_rate, config.whisper_model)

            # Tone: transcription complete
            if TONES_AVAILABLE:
                play_tone_transcribed()

            if not text.strip():
                print("⚠️  No speech detected, try again.")
                continue

            print(f"📝 You said: {text}")

            # Check for exit commands
            if text.lower().strip() in ("quit", "exit", "goodbye", "bye"):
                print("👋 Goodbye!")
                await speak("Goodbye!", config.voice, rate)
                pause_ctrl.stop_listener()
                break

            # Send to agent (tagged so agent knows it's voice chat)
            print("🤖 Thinking...")
            tagged_message = f"{VOICE_CHAT_TAG}\n{text}"
            response = await backend.send_message(config.agent_id, tagged_message)
            print(f"💬 Agent: {response}")

            # Tone: about to synthesize speech
            if TONES_AVAILABLE:
                play_tone_synthesizing()

            # Speak the response
            print("🔊 Speaking...")
            # Tone: about to speak
            if TONES_AVAILABLE:
                play_tone_speaking()
            await speak(response, config.voice, rate)

        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            pause_ctrl.stop_listener()
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            # Continue the loop on error rather than crashing
            continue


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VoiceChat - Voice interface for Letta agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Talk to Opus (default voice: Emma)
    python main.py --agent-id agent-97fff6de-4d5e-4820-b459-0918489b0a02

    # Try different voices
    python main.py --agent-id <id> --voice Mike
    python main.py --agent-id <id> --voice Carter

    # Use a smaller Whisper model for faster transcription
    python main.py --agent-id <id> --whisper-model tiny
        """,
    )
    parser.add_argument(
        "--agent-id",
        required=True,
        help="Letta agent ID to talk to",
    )
    parser.add_argument(
        "--voice",
        default="Emma",
        choices=["Emma", "Mike", "Carter", "Davis", "Frank", "Grace"],
        help="VibeVoice voice preset (default: Emma)",
    )
    parser.add_argument(
        "--whisper-model",
        default="large-v3-turbo",
        choices=["tiny", "base", "small", "medium", "large", "large-v3-turbo"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--letta-url",
        default="http://localhost:8283",
        help="Letta server URL (default: http://localhost:8283)",
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Use Voice Activity Detection (hands-free mode). Requires VAD support.",
    )
    parser.add_argument(
        "--vad-silence-seconds",
        type=float,
        default=4.0,
        help="Seconds of silence to end recording in VAD mode (default: 4.0)",
    )

    args = parser.parse_args()

    # Check VAD availability if requested
    if args.vad and not VAD_AVAILABLE:
        print("❌ VAD mode requested but not available. Install VAD support or use Enter-to-stop mode.")
        sys.exit(1)

    config = VoiceChatConfig(
        agent_id=args.agent_id,
        letta_base_url=args.letta_url,
        voice=args.voice,
        whisper_model=args.whisper_model,
    )

    # Initialize TTS with selected voice
    import os
    voice_path = os.path.join(os.path.dirname(__file__), "voices", f"en-{args.voice}_{'woman' if args.voice in ('Emma', 'Grace') else 'man'}.pt")
    init_tts(voice_path=voice_path)

    # Run the async loop
    try:
        asyncio.run(voice_chat_loop(
            config,
            rate=None,  # Rate not used with VibeVoice
            use_vad=args.vad,
            vad_silence_seconds=args.vad_silence_seconds,
        ))
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()
