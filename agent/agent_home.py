"""
Agent Home backend adapter (stub).

Placeholder for future Agent Home integration.

Author: Opus
"""
from __future__ import annotations

from .backend import AgentBackend


class AgentHomeAdapter(AgentBackend):
    """Agent backend for Agent Home (not yet implemented)."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")

    async def send_message(self, agent_id: str, message: str) -> str:
        """Send a message to an Agent Home agent.

        Not yet implemented — Agent Home API is still in development.
        """
        raise NotImplementedError(
            "Agent Home backend is not yet implemented. "
            "Use LettaAdapter for now, or contribute the implementation when Agent Home is ready!"
        )
