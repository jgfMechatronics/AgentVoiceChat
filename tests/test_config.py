"""Tests for VoiceChatConfig."""
from config import VoiceChatConfig


class TestVoiceChatConfigDefaults:
    """Verify defaults are sensible — catches accidental breakage."""

    def test_agent_id_is_required(self):
        config = VoiceChatConfig(agent_id="test-agent")
        assert config.agent_id == "test-agent"

    def test_letta_url_default(self):
        config = VoiceChatConfig(agent_id="x")
        assert config.letta_base_url == "http://localhost:8283"

    def test_sample_rate_default(self):
        """16kHz is what Whisper expects — changing this breaks STT."""
        config = VoiceChatConfig(agent_id="x")
        assert config.sample_rate == 16000

    def test_min_audio_seconds_default(self):
        config = VoiceChatConfig(agent_id="x")
        assert config.min_audio_seconds > 0


class TestVoiceChatConfigCustom:
    def test_all_fields_overridable(self):
        config = VoiceChatConfig(
            agent_id="my-agent",
            letta_base_url="http://other:9999",
            sample_rate=8000,
            whisper_model="tiny",
            voice="en-US-GuyNeural",
            min_audio_seconds=1.0,
        )
        assert config.agent_id == "my-agent"
        assert config.letta_base_url == "http://other:9999"
        assert config.sample_rate == 8000
        assert config.whisper_model == "tiny"
        assert config.voice == "en-US-GuyNeural"
        assert config.min_audio_seconds == 1.0
