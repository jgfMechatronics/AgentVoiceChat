"""
Letta agent backend adapter.

Implements AgentBackend for the Letta API.

Author: Opus
"""
from __future__ import annotations

import httpx

from .backend import AgentBackend


class LettaAdapter(AgentBackend):
    """Agent backend that talks to a Letta server."""

    def __init__(self, base_url: str = "http://localhost:8283"):
        self.base_url = base_url.rstrip("/")

    async def send_message(self, agent_id: str, message: str) -> str:
        """Send a message to a Letta agent and return the response.

        Args:
            agent_id: The Letta agent ID (e.g., "agent-97fff6de-4d5e-4820-b459-0918489b0a02")
            message: The user's message text.

        Returns:
            The agent's response text.

        Raises:
            httpx.HTTPStatusError: If the API request fails.
        """
        url = f"{self.base_url}/v1/agents/{agent_id}/messages"
        payload = {"messages": [{"role": "user", "content": message}]}

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        # Extract assistant message from response
        # Letta returns {"messages": [...]} where we look for message_type == "assistant_message"
        for msg in data.get("messages", []):
            if msg.get("message_type") == "assistant_message" and msg.get("content"):
                return msg["content"]

        # Fallback if no assistant message found
        return "(No response from agent)"
