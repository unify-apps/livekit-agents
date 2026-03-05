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

"""Utility types and helpers for the UnifyApps LiveKit agent integration.

This module provides:
- ``MetadataConfig``: a dataclass that carries per-session configuration parsed
  from room metadata (e.g. agent_id, case_id, heartbeat interval).
- ``start_heartbeat_logger``: a lightweight async helper that emits a
  structured INFO-level heartbeat log at a configurable interval so that
  idle-but-healthy sessions can be distinguished from silently hung ones.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default heartbeat interval (seconds).  0 disables the feature.
# ---------------------------------------------------------------------------
_DEFAULT_HEARTBEAT_INTERVAL: int = 60


@dataclass
class MetadataConfig:
    """Configuration extracted from LiveKit room metadata.

    Attributes
    ----------
    agent_id:
        Unique identifier for the agent instance.
    case_id:
        Business-level case / ticket identifier associated with the session.
    room_name:
        The LiveKit room name the agent is connected to.
    heartbeat_interval_seconds:
        How often (in seconds) the heartbeat logger should emit a diagnostic
        log line.  Defaults to 60.  Set to 0 to disable heartbeat logging
        entirely.
    extra:
        Arbitrary additional key/value pairs parsed from metadata that are not
        covered by the typed fields above.
    """

    agent_id: str = ""
    case_id: str = ""
    room_name: str = ""
    heartbeat_interval_seconds: int = _DEFAULT_HEARTBEAT_INTERVAL
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience factory
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict) -> "MetadataConfig":
        """Build a ``MetadataConfig`` from a plain dictionary.

        Unknown keys are stored in ``extra`` so that callers can access
        provider-specific fields without losing data.

        Parameters
        ----------
        data:
            Dictionary typically obtained by ``json.loads(room.metadata)``.

        Returns
        -------
        MetadataConfig
        """
        known_fields = {"agent_id", "case_id", "room_name", "heartbeat_interval_seconds"}
        kwargs: dict = {}
        extra: dict = {}

        for key, value in data.items():
            if key in known_fields:
                kwargs[key] = value
            else:
                extra[key] = value

        # Validate heartbeat_interval_seconds is a non-negative integer.
        if "heartbeat_interval_seconds" in kwargs:
            raw = kwargs["heartbeat_interval_seconds"]
            try:
                interval = int(raw)
                if interval < 0:
                    logger.warning(
                        "heartbeat_interval_seconds must be >= 0, got %r; using default %d",
                        raw,
                        _DEFAULT_HEARTBEAT_INTERVAL,
                    )
                    interval = _DEFAULT_HEARTBEAT_INTERVAL
                kwargs["heartbeat_interval_seconds"] = interval
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid heartbeat_interval_seconds value %r; using default %d",
                    raw,
                    _DEFAULT_HEARTBEAT_INTERVAL,
                )
                kwargs["heartbeat_interval_seconds"] = _DEFAULT_HEARTBEAT_INTERVAL

        return cls(**kwargs, extra=extra)


# ---------------------------------------------------------------------------
# Heartbeat logger
# ---------------------------------------------------------------------------


async def start_heartbeat_logger(
    room_name: str,
    case_id: str,
    agent_id: str,
    interval: int,
) -> None:
    """Emit a periodic structured heartbeat log while the session is active.

    This coroutine is intended to be wrapped in an ``asyncio.Task`` and
    cancelled when the session ends.  It handles ``asyncio.CancelledError``
    cleanly so that no spurious tracebacks appear in the logs.

    Parameters
    ----------
    room_name:
        The LiveKit room name – included in every heartbeat log entry.
    case_id:
        Business-level case identifier – included in every heartbeat log entry.
    agent_id:
        Agent instance identifier – included in every heartbeat log entry.
    interval:
        Seconds between heartbeat emissions.  If ``<= 0`` the function returns
        immediately without logging anything (feature disabled).

    Notes
    -----
    * The uptime counter starts from the moment this coroutine begins
      executing, not from when the task is created.
    * The first heartbeat is emitted after the first full ``interval`` has
      elapsed, not immediately on startup.
    """
    if interval <= 0:
        logger.debug(
            "Heartbeat logger disabled (interval=%d) for room=%s agent=%s case=%s",
            interval,
            room_name,
            agent_id,
            case_id,
        )
        return

    session_start: float = time.monotonic()
    logger.debug(
        "Heartbeat logger started",
        extra={
            "room_name": room_name,
            "case_id": case_id,
            "agent_id": agent_id,
            "heartbeat_interval_seconds": interval,
        },
    )

    try:
        while True:
            await asyncio.sleep(interval)
            uptime_seconds = int(time.monotonic() - session_start)
            logger.info(
                "Agent heartbeat – session is alive",
                extra={
                    "room_name": room_name,
                    "case_id": case_id,
                    "agent_id": agent_id,
                    "uptime_seconds": uptime_seconds,
                },
            )
    except asyncio.CancelledError:
        logger.debug(
            "Heartbeat logger cancelled",
            extra={
                "room_name": room_name,
                "case_id": case_id,
                "agent_id": agent_id,
            },
        )
        # Re-raise so the task is properly marked as cancelled.
        raise
