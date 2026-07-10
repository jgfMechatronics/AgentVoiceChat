"""Tests for VibeVoice TTS engine (tts_vibevoice.py).

TDD approach: tests written incrementally, implementation follows.

Authors: Opus, Sonnet
"""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_audio_output() -> MagicMock:
    """Fake tensor mimicking VibeVoice speech_outputs[0]."""
    audio_data = np.zeros(24000, dtype=np.float32)  # 1s silence at 24kHz
    tensor = MagicMock()
    tensor.cpu.return_value.float.return_value.numpy.return_value = audio_data
    return tensor


@pytest.fixture
def mock_engine(mock_audio_output) -> "VibeVoiceTTSEngine":
    """VibeVoiceTTSEngine with all heavy internals mocked.

    Bypasses __init__ entirely via object.__new__ — for testing
    generate/speak logic only. Init tests live in TestVibeVoiceTTSEngineInit.
    """
    import tts_vibevoice
    from tts_vibevoice import VibeVoiceTTSEngine

    # Inject mock torch into the module (since _lazy_import wasn't called)
    mock_torch = MagicMock()
    # Check for actual attribute value (not just existence - MagicMock returns mocks for any attr)
    mock_torch.is_tensor = lambda v: getattr(v, "_is_mock_tensor", False) is True
    tts_vibevoice.torch = mock_torch

    engine = object.__new__(VibeVoiceTTSEngine)
    engine.device = "cpu"
    engine.processor = MagicMock()
    engine.processor.tokenizer = MagicMock()
    engine.processor.process_input_with_cached_prompt.return_value = {}
    engine.model = MagicMock()
    engine.model.generate.return_value.speech_outputs = [mock_audio_output]
    engine.voice_prompt = MagicMock()
    return engine


# ---------------------------------------------------------------------------
# TestVibeVoiceTTSEngineInit
# ---------------------------------------------------------------------------

class TestVibeVoiceTTSEngineInit:
    """Tests for engine initialization and configuration."""

    @patch("tts_vibevoice.torch")
    @patch("tts_vibevoice.VibeVoiceStreamingProcessor")
    @patch("tts_vibevoice.VibeVoiceStreamingForConditionalGenerationInference")
    def test_init_loads_model_processor_and_voice(
        self, mock_model_class, mock_processor_class, mock_torch
    ):
        """Engine init loads model, processor, and voice prompt."""
        mock_model_instance = MagicMock()
        mock_model_class.from_pretrained.return_value = mock_model_instance
        mock_processor_class.from_pretrained.return_value = MagicMock()
        mock_torch.load.return_value = {"fake": "voice_prompt"}
        mock_torch.bfloat16 = "bfloat16"
        mock_torch.float32 = "float32"

        from tts_vibevoice import VibeVoiceTTSEngine

        engine = VibeVoiceTTSEngine(
            model_path="test/model",
            voice_path="/test/voice.pt",
            device="cuda",
        )

        mock_model_class.from_pretrained.assert_called_once()
        mock_processor_class.from_pretrained.assert_called_once()
        mock_torch.load.assert_called_once_with(
            "/test/voice.pt", map_location="cuda", weights_only=False
        )
        mock_model_instance.eval.assert_called_once()
        mock_model_instance.set_ddpm_inference_steps.assert_called_once_with(num_steps=5)

    @patch("tts_vibevoice.torch")
    @patch("tts_vibevoice.VibeVoiceStreamingProcessor")
    @patch("tts_vibevoice.VibeVoiceStreamingForConditionalGenerationInference")
    def test_init_cuda_uses_bfloat16_and_sdpa(
        self, mock_model_class, mock_processor_class, mock_torch
    ):
        """CUDA device uses bfloat16 dtype and sdpa attention."""
        mock_torch.bfloat16 = "bfloat16"
        mock_torch.float32 = "float32"

        from tts_vibevoice import VibeVoiceTTSEngine

        VibeVoiceTTSEngine(
            model_path="test/model",
            voice_path="/test/voice.pt",
            device="cuda",
        )

        call_kwargs = mock_model_class.from_pretrained.call_args.kwargs
        assert call_kwargs["torch_dtype"] == "bfloat16"
        assert call_kwargs["attn_implementation"] == "sdpa"

    @patch("tts_vibevoice.torch")
    @patch("tts_vibevoice.VibeVoiceStreamingProcessor")
    @patch("tts_vibevoice.VibeVoiceStreamingForConditionalGenerationInference")
    def test_init_cpu_uses_float32(
        self, mock_model_class, mock_processor_class, mock_torch
    ):
        """CPU device uses float32 dtype."""
        mock_torch.bfloat16 = "bfloat16"
        mock_torch.float32 = "float32"

        from tts_vibevoice import VibeVoiceTTSEngine

        VibeVoiceTTSEngine(
            model_path="test/model",
            voice_path="/test/voice.pt",
            device="cpu",
        )

        call_kwargs = mock_model_class.from_pretrained.call_args.kwargs
        assert call_kwargs["torch_dtype"] == "float32"


# ---------------------------------------------------------------------------
# TestVibeVoiceTTSEngineGenerate
# ---------------------------------------------------------------------------

class TestVibeVoiceTTSEngineGenerate:
    """Tests for _generate_sync: input processing, model call, output format."""

    def test_returns_float32_numpy_array(self, mock_engine):
        """Output must be a float32 numpy array regardless of tensor dtype."""
        result = mock_engine._generate_sync("hello world")
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32

    def test_passes_text_to_processor(self, mock_engine):
        """Processor receives the exact text string."""
        mock_engine._generate_sync("test phrase")
        kwargs = mock_engine.processor.process_input_with_cached_prompt.call_args.kwargs
        assert kwargs["text"] == "test phrase"

    def test_processor_called_with_expected_kwargs(self, mock_engine):
        """Processor call includes padding and tensor format flags."""
        mock_engine._generate_sync("hello")
        kwargs = mock_engine.processor.process_input_with_cached_prompt.call_args.kwargs
        assert kwargs["padding"] is True
        assert kwargs["return_tensors"] == "pt"
        assert kwargs["return_attention_mask"] is True

    @patch("tts_vibevoice.copy.deepcopy")
    def test_deepcopies_voice_prompt_before_generate(self, mock_deepcopy, mock_engine):
        """voice_prompt must be deepcopied to prevent mutation across calls."""
        mock_engine._generate_sync("hello")
        mock_deepcopy.assert_called_once_with(mock_engine.voice_prompt)

    @patch("tts_vibevoice.copy.deepcopy")
    def test_deepcopy_result_passed_as_all_prefilled_outputs(self, mock_deepcopy, mock_engine):
        """The deepcopy result — not the original — goes to model.generate."""
        fake_copy = MagicMock()
        mock_deepcopy.return_value = fake_copy
        mock_engine._generate_sync("hello")
        kwargs = mock_engine.model.generate.call_args.kwargs
        assert kwargs["all_prefilled_outputs"] is fake_copy

    def test_model_generate_called_with_expected_kwargs(self, mock_engine):
        """model.generate receives cfg_scale and tokenizer."""
        mock_engine._generate_sync("hello")
        kwargs = mock_engine.model.generate.call_args.kwargs
        assert kwargs["cfg_scale"] == 1.5
        assert kwargs["tokenizer"] is mock_engine.processor.tokenizer

    def test_moves_tensor_inputs_to_device(self, mock_engine):
        """Tensor-typed inputs in processor output are moved to engine.device."""
        tensor_mock = MagicMock()
        tensor_mock._is_mock_tensor = True  # Matches fixture's is_tensor lambda
        mock_engine.processor.process_input_with_cached_prompt.return_value = {
            "input_ids": tensor_mock,
            "non_tensor": "plain_string",
        }
        mock_engine._generate_sync("hello")
        tensor_mock.to.assert_called_once_with(mock_engine.device)

    def test_skips_to_for_non_tensor_inputs(self, mock_engine):
        """Non-tensor inputs pass through without .to() being called."""
        non_tensor = MagicMock()  # No _is_mock_tensor attr → is_tensor returns False
        mock_engine.processor.process_input_with_cached_prompt.return_value = {
            "some_key": non_tensor,
        }
        mock_engine._generate_sync("hello")
        non_tensor.to.assert_not_called()


# ---------------------------------------------------------------------------
# TestVibeVoiceTTSEngineSpeak
# ---------------------------------------------------------------------------

class TestVibeVoiceTTSEngineSpeak:
    """Tests for the async speak() interface."""

    @pytest.mark.asyncio
    async def test_speak_returns_audio_array(self, mock_engine):
        """speak() returns the numpy array regardless of play flag."""
        result = await mock_engine.speak("hello", play=False)
        assert isinstance(result, np.ndarray)

    @pytest.mark.asyncio
    @patch("tts_vibevoice.sd.play")
    @patch("tts_vibevoice.sd.wait")
    async def test_speak_play_true_calls_sounddevice(self, mock_wait, mock_play, mock_engine):
        """play=True should invoke sd.play and sd.wait."""
        await mock_engine.speak("hello", play=True)
        mock_play.assert_called_once()
        mock_wait.assert_called_once()

    @pytest.mark.asyncio
    @patch("tts_vibevoice.sd.play")
    async def test_speak_play_false_skips_sounddevice(self, mock_play, mock_engine):
        """play=False should not invoke sd.play."""
        await mock_engine.speak("hello", play=False)
        mock_play.assert_not_called()

    @pytest.mark.asyncio
    @patch("tts_vibevoice.sd.play")
    @patch("tts_vibevoice.sd.wait")
    async def test_speak_plays_at_24khz(self, mock_wait, mock_play, mock_engine):
        """Audio must be played at 24kHz sample rate."""
        await mock_engine.speak("hello", play=True)
        play_args = mock_play.call_args
        samplerate = play_args.args[1] if len(play_args.args) > 1 else play_args.kwargs.get("samplerate")
        assert samplerate == 24000
