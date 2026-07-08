"""
Tests for agent/letta.py

Author: Opus
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.letta import LettaAdapter


class TestLettaAdapterInit:
    """Tests for LettaAdapter initialization."""

    def test_stores_base_url(self):
        adapter = LettaAdapter("http://example.com:8080")
        assert adapter.base_url == "http://example.com:8080"

    def test_strips_trailing_slash(self):
        adapter = LettaAdapter("http://example.com:8080/")
        assert adapter.base_url == "http://example.com:8080"

    def test_default_base_url(self):
        adapter = LettaAdapter()
        assert adapter.base_url == "http://localhost:8283"


class TestLettaAdapterSendMessage:
    """Tests for LettaAdapter.send_message()."""

    @pytest.fixture
    def adapter(self):
        return LettaAdapter("http://test-server:8283")

    @pytest.fixture
    def mock_httpx(self):
        """Mock httpx.AsyncClient.
        
        Yields a (client, response) tuple where:
        - client is the AsyncClient mock (for asserting on .post() calls)
        - response is the Response mock (for setting .json() return values)
        """
        with patch("agent.letta.httpx.AsyncClient") as mock:
            mock_client = AsyncMock()
            mock_response = MagicMock()  # Response methods are sync
            mock_client.post.return_value = mock_response
            mock.return_value.__aenter__.return_value = mock_client
            yield mock_client, mock_response

    async def test_posts_to_correct_url(self, adapter, mock_httpx):
        client, response = mock_httpx
        response.json.return_value = {
            "messages": [{"message_type": "assistant_message", "content": "Hi"}]
        }

        await adapter.send_message("agent-123", "Hello")

        client.post.assert_called_once()
        call_args = client.post.call_args
        assert call_args[0][0] == "http://test-server:8283/v1/agents/agent-123/messages"

    async def test_sends_correct_payload(self, adapter, mock_httpx):
        client, response = mock_httpx
        response.json.return_value = {
            "messages": [{"message_type": "assistant_message", "content": "Hi"}]
        }

        await adapter.send_message("agent-123", "Hello world")

        call_args = client.post.call_args
        assert call_args[1]["json"] == {
            "messages": [{"role": "user", "content": "Hello world"}]
        }

    async def test_extracts_assistant_message_content(self, adapter, mock_httpx):
        _, response = mock_httpx
        response.json.return_value = {
            "messages": [
                {"message_type": "system_message", "content": "System stuff"},
                {"message_type": "assistant_message", "content": "Hello! How can I help?"},
                {"message_type": "tool_call", "content": "..."},
            ]
        }

        result = await adapter.send_message("agent-123", "Hi")

        assert result == "Hello! How can I help?"

    async def test_returns_fallback_when_no_assistant_message(self, adapter, mock_httpx):
        _, response = mock_httpx
        response.json.return_value = {
            "messages": [{"message_type": "system_message", "content": "System"}]
        }

        result = await adapter.send_message("agent-123", "Hi")

        assert result == "(No response from agent)"

    async def test_returns_fallback_when_empty_messages(self, adapter, mock_httpx):
        _, response = mock_httpx
        response.json.return_value = {"messages": []}

        result = await adapter.send_message("agent-123", "Hi")

        assert result == "(No response from agent)"

    async def test_returns_fallback_when_assistant_content_is_none(self, adapter, mock_httpx):
        _, response = mock_httpx
        response.json.return_value = {
            "messages": [{"message_type": "assistant_message", "content": None}]
        }

        result = await adapter.send_message("agent-123", "Hi")

        assert result == "(No response from agent)"

    async def test_raises_on_http_error(self, adapter, mock_httpx):
        import httpx
        _, response = mock_httpx
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Not found", request=MagicMock(), response=MagicMock()
        )

        with pytest.raises(httpx.HTTPStatusError):
            await adapter.send_message("agent-123", "Hi")
