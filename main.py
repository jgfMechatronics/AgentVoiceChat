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

from config import VoiceChatConfig
from audio import record_until_enter
from stt import transcribe
from tts import speak
from agent.letta import LettaAdapter

# Default speech rate - +20% faster than normal for better conversational flow
DEFAULT_RATE = "+20%"



# Preamble sent to agent on voice chat connect
VOICE_CHAT_PREAMBLE = (
    "Voice chat connected. Please keep responses conversational — "
    "no code blocks, no markdown. Plain text and emojis are fine."
)

# Tag prepended to all voice chat messages so agent knows the modality
VOICE_CHAT_TAG = "[VoiceChat]"


async def voice_chat_loop(config: VoiceChatConfig, rate: str = DEFAULT_RATE) -> None:
    """Main voice chat loop."""
    backend = LettaAdapter(config.letta_base_url)

    print("\n" + "=" * 50)
    print("VoiceChat - Voice interface for Letta agents")
    print("=" * 50)
    print(f"Agent ID: {config.agent_id}")
    print(f"Voice: {config.voice}")
    print(f"Whisper model: {config.whisper_model}")
    print("=" * 50)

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

    print("\nPress Enter to start recording, Enter again to stop.")
    print("Say 'quit' or 'exit' to end the session.")
    print("Ctrl+C to force quit.\n")

    while True:
        try:
            # Wait for user to press Enter to start
            input("🎙️  [Press Enter to start recording]")

            # Record until Enter pressed again
            audio = record_until_enter(config.sample_rate)

            # Check if we got enough audio
            duration = len(audio) / config.sample_rate
            if duration < config.min_audio_seconds:
                print(f"⚠️  Recording too short ({duration:.1f}s), skipping...")
                continue

            # Transcribe
            print("🔄 Transcribing...")
            text = transcribe(audio, config.sample_rate, config.whisper_model)

            if not text.strip():
                print("⚠️  No speech detected, try again.")
                continue

            print(f"📝 You said: {text}")

            # Check for exit commands
            if text.lower().strip() in ("quit", "exit", "goodbye", "bye"):
                print("👋 Goodbye!")
                await speak("Goodbye!", config.voice, rate)
                break

            # Send to agent (tagged so agent knows it's voice chat)
            print("🤖 Thinking...")
            tagged_message = f"{VOICE_CHAT_TAG}\n{text}"
            response = await backend.send_message(config.agent_id, tagged_message)
            print(f"💬 Agent: {response}")

            # Speak the response
            print("🔊 Speaking...")
            await speak(response, config.voice, rate)

        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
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
    # Talk to Opus (default voice)
    python main.py --agent-id agent-97fff6de-4d5e-4820-b459-0918489b0a02

    # Talk to Sonnet with their voice
    python main.py --agent-id agent-ed4e2792-d2d9-45c3-8646-1eb57113d35f --voice en-GB-SoniaNeural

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
        default="en-US-JennyNeural",
        help="edge-tts voice name (default: en-US-JennyNeural / Opus's voice)",
    )
    parser.add_argument(
        "--speed",
        default=DEFAULT_RATE,
        help="Speech rate adjustment, e.g. '+20%%', '+50%%', '-10%%' (default: +20%%)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--letta-url",
        default="http://localhost:8283",
        help="Letta server URL (default: http://localhost:8283)",
    )

    args = parser.parse_args()

    config = VoiceChatConfig(
        agent_id=args.agent_id,
        letta_base_url=args.letta_url,
        voice=args.voice,
        whisper_model=args.whisper_model,
    )

    # Run the async loop
    try:
        asyncio.run(voice_chat_loop(config, args.speed))
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)


if __name__ == "__main__":
    main()
