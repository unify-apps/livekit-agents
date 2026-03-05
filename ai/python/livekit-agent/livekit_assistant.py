"""LiveKit assistant entrypoint.

This module defines the ``entrypoint`` function that is registered with
the LiveKit worker. It parses room metadata, logs the resolved
configuration for operator observability, and delegates to
``SingleAgentProcessor`` to run the session.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from livekit.agents import JobContext

from livekit_utils import MetadataConfig
from single_agent import SingleAgentProcessor

logger = logging.getLogger(__name__)


async def entrypoint(ctx: JobContext, llm: Any, session: Any) -> None:
    """Main entrypoint for the LiveKit assistant agent.

    Parses room metadata into a :class:`~livekit_utils.MetadataConfig`,
    emits an initialization log line that includes all resolved
    configuration values (including ``skip_welcome_message``) so
    operators can confirm the flag was read correctly, then hands off
    to :class:`~single_agent.SingleAgentProcessor` to run the session.

    Args:
        ctx: The LiveKit job context for the current session.
        llm: The language model instance (realtime or non-realtime).
        session: The agent session object.
    """
    await ctx.connect()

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

    logger.info(
        "LiveKit assistant initializing: room=%s "
        "observer_mode=%s "
        "welcome_message_instructions=%r "
        "skip_welcome_message=%s",
        ctx.room.name,
        metadata_config.observer_mode,
        metadata_config.welcome_message_instructions,
        metadata_config.skip_welcome_message,
        extra={"room": ctx.room.name},
    )

    processor = SingleAgentProcessor(ctx=ctx, llm=llm, session=session)
    await processor.run()
