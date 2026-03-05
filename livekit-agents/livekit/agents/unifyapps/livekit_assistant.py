# Copyright 2024 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiveKit assistant entrypoint.

This module wires together the ``MetadataConfig``, ``SingleAgentProcessor``,
and the LiveKit ``JobContext`` to produce a complete agent entrypoint function.

The ``entrypoint`` coroutine is the function registered with the LiveKit
worker framework.  It is responsible for:

1. Parsing room metadata into a ``MetadataConfig``.
2. Building the ``AgentSession`` and ``Agent``.
3. Delegating lifecycle management (including heartbeat logging) to
   ``SingleAgentProcessor.run()``.
4. Ensuring the heartbeat task is cancelled on *any* initialization failure
   so that no dangling background tasks are left behind.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Optional

from livekit.agents import Agent, AgentSession, JobContext

from .livekit_utils import MetadataConfig, start_heartbeat_logger
from .single_agent import SingleAgentProcessor

logger = logging.getLogger(__name__)


async def entrypoint(ctx: JobContext) -> None:
    """LiveKit agent entrypoint.

    This function is called by the LiveKit worker framework for each new room
    assignment.  It:

    1. Connects to the room.
    2. Parses room metadata into a ``MetadataConfig``.
    3. Constructs the ``AgentSession`` and ``Agent``.
    4. Delegates to ``SingleAgentProcessor.run()`` which manages the full
       session lifecycle including heartbeat logging.

    If an exception occurs *before* ``SingleAgentProcessor.run()`` is entered
    (i.e. during initialization), any heartbeat task that was already started
    is cancelled here to prevent dangling background tasks.

    Parameters
    ----------
    ctx:
        The ``JobContext`` provided by the LiveKit worker framework.
    """
    await ctx.connect()

    # -----------------------------------------------------------------------
    # Parse metadata
    # -----------------------------------------------------------------------
    config = _parse_metadata(ctx)

    logger.info(
        "Entrypoint: initializing agent",
        extra={
            "room_name": config.room_name,
            "case_id": config.case_id,
            "agent_id": config.agent_id,
        },
    )

    # -----------------------------------------------------------------------
    # Build session and agent
    # -----------------------------------------------------------------------
    # A heartbeat task may be started *before* the session is fully
    # initialised so that we can cancel it in the error path below.
    heartbeat_task: Optional[asyncio.Task] = None

    try:
        session = AgentSession()
        agent = Agent(
            instructions="You are a helpful assistant.",
        )

        # Start a provisional heartbeat task so that if session.start() raises
        # we still cancel it cleanly rather than leaking it.
        heartbeat_task = asyncio.create_task(
            start_heartbeat_logger(
                room_name=config.room_name,
                case_id=config.case_id,
                agent_id=config.agent_id,
                interval=config.heartbeat_interval_seconds,
            ),
            name=f"heartbeat_logger_init_{config.room_name}",
        )

        # Delegate full lifecycle management to SingleAgentProcessor.
        # The processor will cancel its own heartbeat task on teardown;
        # we cancel the provisional one here first to avoid duplicates.
        await _cancel_task(heartbeat_task)
        heartbeat_task = None

        processor = SingleAgentProcessor(
            ctx=ctx,
            config=config,
            session=session,
            agent=agent,
        )
        await processor.run()

    except Exception:
        logger.exception(
            "Entrypoint: unhandled exception during agent initialization",
            extra={
                "room_name": config.room_name,
                "case_id": config.case_id,
                "agent_id": config.agent_id,
            },
        )
        # Cancel any dangling heartbeat task to avoid resource leaks.
        if heartbeat_task is not None:
            await _cancel_task(heartbeat_task)
        raise


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _parse_metadata(ctx: JobContext) -> MetadataConfig:
    """Parse room metadata into a ``MetadataConfig``.

    Falls back to an empty config if the metadata is absent or malformed.

    Parameters
    ----------
    ctx:
        The ``JobContext`` whose ``room.metadata`` will be parsed.

    Returns
    -------
    MetadataConfig
    """
    raw_metadata = getattr(ctx.room, "metadata", None) or "{}"
    try:
        data = json.loads(raw_metadata)
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning(
            "Failed to parse room metadata; using defaults. Error: %s",
            exc,
        )
        data = {}

    # Inject room_name from the room object if not present in metadata.
    if "room_name" not in data:
        data["room_name"] = getattr(ctx.room, "name", "") or ""

    return MetadataConfig.from_dict(data)


async def _cancel_task(task: asyncio.Task) -> None:
    """Cancel an asyncio task and await its completion.

    Parameters
    ----------
    task:
        The task to cancel.  If the task is already done this is a no-op.
    """
    if task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
