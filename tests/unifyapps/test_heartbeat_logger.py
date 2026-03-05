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

"""Unit tests for the heartbeat logger and MetadataConfig.

Test coverage:
- ``start_heartbeat_logger`` emits log records at the expected interval.
- ``start_heartbeat_logger`` handles ``asyncio.CancelledError`` cleanly.
- ``start_heartbeat_logger`` is a no-op when ``interval == 0``.
- ``MetadataConfig.from_dict`` correctly parses ``heartbeat_interval_seconds``.
- ``MetadataConfig.from_dict`` applies the default when the value is invalid.
- ``SingleAgentProcessor`` starts and cancels the heartbeat task correctly.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit.agents.unifyapps.livekit_utils import (
    MetadataConfig,
    _DEFAULT_HEARTBEAT_INTERVAL,
    start_heartbeat_logger,
)
from livekit.agents.unifyapps.single_agent import SingleAgentProcessor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _LogCapture(logging.Handler):
    """Simple in-memory log handler for test assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        self.records.append(record)

    def messages(self) -> List[str]:
        return [r.getMessage() for r in self.records]

    def info_messages(self) -> List[str]:
        return [r.getMessage() for r in self.records if r.levelno == logging.INFO]


# ---------------------------------------------------------------------------
# MetadataConfig tests
# ---------------------------------------------------------------------------


class TestMetadataConfig:
    """Tests for ``MetadataConfig`` construction and field parsing."""

    def test_defaults(self) -> None:
        """An empty dict produces a config with sensible defaults."""
        cfg = MetadataConfig.from_dict({})
        assert cfg.agent_id == ""
        assert cfg.case_id == ""
        assert cfg.room_name == ""
        assert cfg.heartbeat_interval_seconds == _DEFAULT_HEARTBEAT_INTERVAL
        assert cfg.extra == {}

    def test_known_fields_parsed(self) -> None:
        """Known fields are mapped to typed attributes."""
        cfg = MetadataConfig.from_dict(
            {
                "agent_id": "agent-42",
                "case_id": "case-99",
                "room_name": "room-abc",
                "heartbeat_interval_seconds": 30,
            }
        )
        assert cfg.agent_id == "agent-42"
        assert cfg.case_id == "case-99"
        assert cfg.room_name == "room-abc"
        assert cfg.heartbeat_interval_seconds == 30

    def test_unknown_fields_go_to_extra(self) -> None:
        """Unknown keys are stored in ``extra`` without raising."""
        cfg = MetadataConfig.from_dict({"foo": "bar", "baz": 123})
        assert cfg.extra == {"foo": "bar", "baz": 123}

    def test_heartbeat_zero_disables(self) -> None:
        """Setting ``heartbeat_interval_seconds`` to 0 is valid and disables the feature."""
        cfg = MetadataConfig.from_dict({"heartbeat_interval_seconds": 0})
        assert cfg.heartbeat_interval_seconds == 0

    def test_heartbeat_negative_falls_back_to_default(self) -> None:
        """A negative interval is rejected and the default is used instead."""
        cfg = MetadataConfig.from_dict({"heartbeat_interval_seconds": -5})
        assert cfg.heartbeat_interval_seconds == _DEFAULT_HEARTBEAT_INTERVAL

    def test_heartbeat_invalid_string_falls_back_to_default(self) -> None:
        """A non-numeric string is rejected and the default is used instead."""
        cfg = MetadataConfig.from_dict({"heartbeat_interval_seconds": "not-a-number"})
        assert cfg.heartbeat_interval_seconds == _DEFAULT_HEARTBEAT_INTERVAL

    def test_heartbeat_numeric_string_is_coerced(self) -> None:
        """A numeric string (e.g. from JSON) is coerced to int."""
        cfg = MetadataConfig.from_dict({"heartbeat_interval_seconds": "45"})
        assert cfg.heartbeat_interval_seconds == 45

    def test_direct_construction(self) -> None:
        """Direct dataclass construction works as expected."""
        cfg = MetadataConfig(
            agent_id="a1",
            case_id="c1",
            room_name="r1",
            heartbeat_interval_seconds=120,
        )
        assert cfg.heartbeat_interval_seconds == 120


# ---------------------------------------------------------------------------
# start_heartbeat_logger tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestStartHeartbeatLogger:
    """Tests for the ``start_heartbeat_logger`` coroutine."""

    async def test_disabled_when_interval_zero(self) -> None:
        """When interval is 0 the coroutine returns immediately without logging."""
        handler = _LogCapture()
        target_logger = logging.getLogger("livekit.agents.unifyapps.livekit_utils")
        target_logger.addHandler(handler)
        target_logger.setLevel(logging.DEBUG)

        try:
            # Should complete without sleeping.
            await asyncio.wait_for(
                start_heartbeat_logger(
                    room_name="room-1",
                    case_id="case-1",
                    agent_id="agent-1",
                    interval=0,
                ),
                timeout=1.0,
            )
        finally:
            target_logger.removeHandler(handler)

        # No INFO-level heartbeat messages should have been emitted.
        assert not handler.info_messages()

    async def test_disabled_when_interval_negative(self) -> None:
        """When interval is negative the coroutine returns immediately."""
        await asyncio.wait_for(
            start_heartbeat_logger(
                room_name="room-1",
                case_id="case-1",
                agent_id="agent-1",
                interval=-1,
            ),
            timeout=1.0,
        )

    async def test_emits_at_expected_interval(self) -> None:
        """The logger emits one INFO record per interval tick."""
        handler = _LogCapture()
        target_logger = logging.getLogger("livekit.agents.unifyapps.livekit_utils")
        target_logger.addHandler(handler)
        target_logger.setLevel(logging.INFO)

        # Use a very short interval so the test runs quickly.
        interval_seconds = 0.05  # 50 ms

        task = asyncio.create_task(
            start_heartbeat_logger(
                room_name="room-test",
                case_id="case-test",
                agent_id="agent-test",
                interval=interval_seconds,
            )
        )

        try:
            # Wait long enough for at least 2 heartbeats.
            await asyncio.sleep(interval_seconds * 2.5)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            target_logger.removeHandler(handler)

        info_msgs = handler.info_messages()
        # We expect at least 2 heartbeat messages.
        assert len(info_msgs) >= 2, f"Expected >= 2 heartbeat messages, got {len(info_msgs)}"
        for msg in info_msgs:
            assert "heartbeat" in msg.lower() or "alive" in msg.lower()

    async def test_emits_structured_extra_fields(self) -> None:
        """Each heartbeat record carries room_name, case_id, agent_id, uptime_seconds."""
        handler = _LogCapture()
        target_logger = logging.getLogger("livekit.agents.unifyapps.livekit_utils")
        target_logger.addHandler(handler)
        target_logger.setLevel(logging.INFO)

        interval_seconds = 0.05

        task = asyncio.create_task(
            start_heartbeat_logger(
                room_name="room-structured",
                case_id="case-structured",
                agent_id="agent-structured",
                interval=interval_seconds,
            )
        )

        try:
            await asyncio.sleep(interval_seconds * 1.5)
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            target_logger.removeHandler(handler)

        info_records = [r for r in handler.records if r.levelno == logging.INFO]
        assert info_records, "Expected at least one INFO heartbeat record"

        record = info_records[0]
        assert getattr(record, "room_name", None) == "room-structured"
        assert getattr(record, "case_id", None) == "case-structured"
        assert getattr(record, "agent_id", None) == "agent-structured"
        assert isinstance(getattr(record, "uptime_seconds", None), int)

    async def test_cancellation_is_clean(self) -> None:
        """Cancelling the task does not raise an unhandled exception."""
        task = asyncio.create_task(
            start_heartbeat_logger(
                room_name="room-cancel",
                case_id="case-cancel",
                agent_id="agent-cancel",
                interval=60,  # long interval – will be cancelled before first tick
            )
        )

        # Give the coroutine a moment to start.
        await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert task.cancelled()

    async def test_cancellation_does_not_suppress_error(self) -> None:
        """After cancellation the task is marked cancelled, not done with a result."""
        task = asyncio.create_task(
            start_heartbeat_logger(
                room_name="r",
                case_id="c",
                agent_id="a",
                interval=100,
            )
        )
        await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        assert task.done()
        assert task.cancelled()


# ---------------------------------------------------------------------------
# SingleAgentProcessor heartbeat integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSingleAgentProcessorHeartbeat:
    """Integration-level tests for heartbeat management in ``SingleAgentProcessor``."""

    def _make_processor(
        self,
        heartbeat_interval: int = 60,
        session: object = None,
        agent: object = None,
    ) -> SingleAgentProcessor:
        """Build a ``SingleAgentProcessor`` with mocked dependencies."""
        ctx = MagicMock()
        ctx.room = MagicMock()
        ctx.room.name = "test-room"

        config = MetadataConfig(
            agent_id="agent-test",
            case_id="case-test",
            room_name="test-room",
            heartbeat_interval_seconds=heartbeat_interval,
        )

        if session is None:
            session = MagicMock()
            session.start = AsyncMock()
            session.wait_for_close = AsyncMock()

        if agent is None:
            agent = MagicMock()

        return SingleAgentProcessor(
            ctx=ctx,
            config=config,
            session=session,
            agent=agent,
        )

    async def test_heartbeat_task_started_when_interval_positive(self) -> None:
        """A heartbeat task is created when interval > 0."""
        processor = self._make_processor(heartbeat_interval=60)

        # Patch start_heartbeat_logger to avoid real sleeping.
        async def _fake_heartbeat(*args, **kwargs):
            await asyncio.sleep(9999)  # will be cancelled

        with patch(
            "livekit.agents.unifyapps.single_agent.start_heartbeat_logger",
            side_effect=_fake_heartbeat,
        ):
            run_task = asyncio.create_task(processor.run())
            # Give the event loop a moment to start the heartbeat task.
            await asyncio.sleep(0)
            await asyncio.sleep(0)

            assert processor._heartbeat_task is not None
            assert not processor._heartbeat_task.done()

            # Clean up.
            run_task.cancel()
            with pytest.raises((asyncio.CancelledError, Exception)):
                await run_task

    async def test_heartbeat_task_not_started_when_interval_zero(self) -> None:
        """No heartbeat task is created when interval == 0."""
        processor = self._make_processor(heartbeat_interval=0)

        # run() will call session.start() then session.wait_for_close().
        # We make wait_for_close return immediately.
        processor._session.wait_for_close = AsyncMock(return_value=None)

        await processor.run()

        # The heartbeat task should never have been set (or was None).
        assert processor._heartbeat_task is None

    async def test_heartbeat_task_cancelled_on_session_end(self) -> None:
        """The heartbeat task is cancelled when the session ends normally."""
        processor = self._make_processor(heartbeat_interval=60)

        heartbeat_cancelled = asyncio.Event()

        async def _fake_heartbeat(*args, **kwargs):
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                heartbeat_cancelled.set()
                raise

        with patch(
            "livekit.agents.unifyapps.single_agent.start_heartbeat_logger",
            side_effect=_fake_heartbeat,
        ):
            # Make the session end immediately after start.
            processor._session.wait_for_close = AsyncMock(return_value=None)

            await processor.run()

        assert heartbeat_cancelled.is_set(), "Heartbeat task was not cancelled on session end"

    async def test_heartbeat_task_cancelled_on_session_error(self) -> None:
        """The heartbeat task is cancelled even when the session raises an exception."""
        processor = self._make_processor(heartbeat_interval=60)

        heartbeat_cancelled = asyncio.Event()

        async def _fake_heartbeat(*args, **kwargs):
            try:
                await asyncio.sleep(9999)
            except asyncio.CancelledError:
                heartbeat_cancelled.set()
                raise

        with patch(
            "livekit.agents.unifyapps.single_agent.start_heartbeat_logger",
            side_effect=_fake_heartbeat,
        ):
            # Make the session raise after start.
            processor._session.wait_for_close = AsyncMock(
                side_effect=RuntimeError("session exploded")
            )

            with pytest.raises(RuntimeError, match="session exploded"):
                await processor.run()

        assert heartbeat_cancelled.is_set(), (
            "Heartbeat task was not cancelled after session error"
        )
