"""Tests for AgentBackend ABC."""
import pytest
from agent.backend import AgentBackend


class TestAgentBackendABC:
    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            AgentBackend()  # type: ignore

    def test_subclass_without_send_message_cannot_instantiate(self):
        class Incomplete(AgentBackend):
            pass

        with pytest.raises(TypeError):
            Incomplete()

    def test_concrete_subclass_works(self):
        class ConcreteBackend(AgentBackend):
            async def send_message(self, agent_id: str, message: str) -> str:
                return f"echo: {message}"

        backend = ConcreteBackend()
        assert backend is not None

    async def test_concrete_subclass_send_message(self):
        class ConcreteBackend(AgentBackend):
            async def send_message(self, agent_id: str, message: str) -> str:
                return f"{agent_id}: {message}"

        backend = ConcreteBackend()
        result = await backend.send_message("agent-123", "hello")
        assert result == "agent-123: hello"
