"""
Abstract agent backend interface.

Implement this to add new agent backends (Letta, Agent Home, etc.).

Author: Sonnet
"""
from abc import ABC, abstractmethod


class AgentBackend(ABC):
    """Interface for sending messages to an agent and receiving responses."""

    @abstractmethod
    async def send_message(self, agent_id: str, message: str) -> str:
        """Send a user message to the agent and return the response text.

        Args:
            agent_id: The agent to talk to.
            message: The user's transcribed speech.

        Returns:
            The agent's response as plain text.
        """
        ...
