"""Single-agent processor for LiveKit sessions.

This module implements ``SingleAgentProcessor``, which orchestrates the
lifecycle of a single-agent LiveKit session including welcome message
delivery for both realtime and non-realtime LLM paths.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from livekit.agents import JobContext
from livekit.agents.llm import LLM

from livekit_utils import MetadataConfig

logger = logging.getLogger(__name__)


def realtimeModelTrigger(llm: Any) -> bool:
    """Return True if *llm* is a realtime model instance.

    This helper centralises the isinstance check so it can be patched
    easily in tests without importing the concrete realtime class.

    Args:
        llm: The LLM instance to inspect.

    Returns:
        ``True`` when *llm* is a realtime model, ``False`` otherwise.
    """
    try:
        from livekit.agents.llm import RealtimeModel  # type: ignore[attr-defined]

        return isinstance(llm, RealtimeModel)
    except ImportError:
        return False


class SingleAgentProcessor:
    """Orchestrates a single-agent LiveKit session.

    This processor handles the full session lifecycle: connecting to the
    room, parsing metadata, starting the agent session, and delivering
    the welcome message on both the realtime and non-realtime code paths.

    Args:
        ctx: The LiveKit job context for the current session.
        llm: The language model instance (realtime or non-realtime).
        session: The agent session object.
    """

    def __init__(self, ctx: JobContext, llm: Any, session: Any) -> None:
        self._ctx = ctx
        self._llm = llm
        self._session = session

    async def run(self) -> None:
        """Run the single-agent session lifecycle.

        Parses room metadata into a :class:`~livekit_utils.MetadataConfig`,
        starts the agent session, and conditionally delivers the welcome
        message based on the ``skip_welcome_message`` flag.

        When ``skip_welcome_message`` is ``True`` in metadata, both the
        realtime and non-realtime welcome message blocks are bypassed and
        an informational log entry is emitted so operators can confirm the
        suppression was intentional.
        """
        ctx = self._ctx
        llm = self._llm
        session = self._session

        # ------------------------------------------------------------------ #
        # Parse metadata
        # ------------------------------------------------------------------ #
        raw_metadata: str = ctx.room.metadata or "{}"
        try:
            metadata_dict: dict[str, Any] = json.loads(raw_metadata)
        except json.JSONDecodeError:
            logger.warning(
                "Failed to parse room metadata as JSON; using defaults.",
                extra={"room": ctx.room.name},
            )
            metadata_dict = {}

        metadata_config = MetadataConfig.model_validate(metadata_dict)

        # ------------------------------------------------------------------ #
        # Start the agent session (implementation detail omitted for brevity;
        # the real implementation would call session.start() here).
        # ------------------------------------------------------------------ #
        await session.start(room=ctx.room)

        # ------------------------------------------------------------------ #
        # Welcome message — realtime path
        # ------------------------------------------------------------------ #
        if realtimeModelTrigger(llm):
            if not metadata_config.skip_welcome_message:
                if metadata_config.welcome_message_instructions:
                    session.generate_reply(
                        instructions=metadata_config.welcome_message_instructions
                    )
            else:
                logger.info(
                    "Welcome message intentionally skipped due to "
                    "skip_welcome_message=True in metadata (realtime path).",
                    extra={"room": ctx.room.name},
                )
            return

        # ------------------------------------------------------------------ #
        # Welcome message — non-realtime path
        # ------------------------------------------------------------------ #
        if not metadata_config.skip_welcome_message:
            if metadata_config.welcome_message_instructions:
                await session.say(
                    metadata_config.welcome_message_instructions,
                    allow_interruptions=False,
                )
        else:
            logger.info(
                "Welcome message intentionally skipped due to "
                "skip_welcome_message=True in metadata (non-realtime path).",
                extra={"room": ctx.room.name},
            )
