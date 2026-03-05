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

"""Single-agent processor that manages the full lifecycle of one LiveKit
agent session, including optional heartbeat logging.

The ``SingleAgentProcessor`` class is responsible for:

1. Connecting to the LiveKit room.
2. Creating and starting an ``AgentSession``.
3. Launching a background heartbeat task (if configured).
4. Ensuring the heartbeat task is cancelled cleanly when the session ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Optional

from livekit.agents import Agent, AgentSession, JobContext

from .livekit_utils import MetadataConfig, start_heartbeat_logger

logger = logging.getLogger(__name__)


class SingleAgentProcessor:
    """Manages the lifecycle of a single LiveKit agent session.

    Parameters
    ----------
    ctx:
        The ``JobContext`` provided by the LiveKit worker framework.
    config:
        Parsed metadata configuration for this session.  The
        ``heartbeat_interval_seconds`` field controls whether a background
        heartbeat task is started.
    session:
        A fully-constructed ``AgentSession`` ready to be started.
    agent:
        The ``Agent`` instance to attach to the session.
    """

    def __init__(
        self,
        ctx: JobContext,
        config: MetadataConfig,
        session: AgentSession,
        agent: Agent,
    ) -> None:
        self._ctx = ctx
        self._config = config
        self._session = session
        self._agent = agent
        # Heartbeat task reference – stored so it can be cancelled on teardown.
        self._heartbeat_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Start the agent session and run until the session ends.

        This method:

        1. Starts the ``AgentSession`` with the configured agent and room.
        2. Immediately launches the heartbeat background task (if the
           configured interval is > 0).
        3. Awaits the session completion.
        4. Cancels the heartbeat task in a ``finally`` block so it is always
           cleaned up regardless of how the session terminates.

        Raises
        ------
        Any exception raised by ``AgentSession.start()`` or the session
        itself will propagate to the caller after the heartbeat task has been
        cancelled.
        """
        try:
            # Start the agent session.  This call connects the agent to the
            # room and begins processing audio/text.
            await self._session.start(
                agent=self._agent,
                room=self._ctx.room,
            )

            # Session created successfully – start the heartbeat logger.
            self._heartbeat_task = self._start_heartbeat()

            logger.info(
                "SingleAgentProcessor: session started",
                extra={
                    "room_name": self._config.room_name,
                    "case_id": self._config.case_id,
                    "agent_id": self._config.agent_id,
                },
            )

            # Block until the session is fully closed.
            await self._session.wait_for_close()

        finally:
            await self._cancel_heartbeat()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _start_heartbeat(self) -> Optional[asyncio.Task]:
        """Create and return the heartbeat asyncio task.

        Returns ``None`` when the heartbeat feature is disabled
        (``heartbeat_interval_seconds == 0``).
        """
        interval = self._config.heartbeat_interval_seconds
        if interval <= 0:
            return None

        task = asyncio.create_task(
            start_heartbeat_logger(
                room_name=self._config.room_name,
                case_id=self._config.case_id,
                agent_id=self._config.agent_id,
                interval=interval,
            ),
            name=f"heartbeat_logger_{self._config.room_name}",
        )
        return task

    async def _cancel_heartbeat(self) -> None:
        """Cancel the heartbeat task and await its completion.

        This is a no-op when no heartbeat task was started.
        """
        if self._heartbeat_task is None:
            return

        if not self._heartbeat_task.done():
            self._heartbeat_task.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await self._heartbeat_task

        self._heartbeat_task = None
