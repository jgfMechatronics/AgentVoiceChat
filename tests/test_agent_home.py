"""
Tests for agent/agent_home.py

Author: Opus
"""
from __future__ import annotations

import pytest

from agent.agent_home import AgentHomeAdapter


class TestAgentHomeAdapter:
    """Tests for AgentHomeAdapter stub."""

    def test_stores_base_url(self):
        adapter = AgentHomeAdapter("http://example.com:8000")
        assert adapter.base_url == "http://example.com:8000"

    def test_strips_trailing_slash(self):
        adapter = AgentHomeAdapter("http://example.com:8000/")
        assert adapter.base_url == "http://example.com:8000"

    def test_default_base_url(self):
        adapter = AgentHomeAdapter()
        assert adapter.base_url == "http://localhost:8000"

    async def test_send_message_raises_not_implemented(self):
        adapter = AgentHomeAdapter()

        with pytest.raises(NotImplementedError) as exc_info:
            await adapter.send_message("agent-123", "Hello")

        assert "Agent Home backend is not yet implemented" in str(exc_info.value)
