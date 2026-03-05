"""Utility classes and helpers for the LiveKit agent.

This module provides shared configuration models and helper utilities
used across the LiveKit agent components.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MetadataConfig(BaseModel):
    """Configuration parsed from LiveKit room metadata.

    This model represents the structured metadata payload attached to a
    LiveKit room. All fields are optional and fall back to safe defaults
    so that agents can operate even when metadata is partially or fully
    absent.

    Attributes:
        welcome_message_instructions: Optional instructions used to generate
            the spoken welcome message at session start. When ``None`` or an
            empty string, no welcome message is produced.
        observer_mode: When ``True``, the agent joins the room in a passive
            observer role and does not interact with participants. Defaults
            to ``False``.
        skip_welcome_message: When ``True``, suppresses the welcome message
            even if ``welcome_message_instructions`` is set. This allows
            operators to temporarily disable the greeting without clearing
            the instructions text, which is useful when the same agent
            configuration is reused across different scenarios. Defaults to
            ``False``.
    """

    welcome_message_instructions: Optional[str] = Field(
        default=None,
        description=(
            "Instructions used to generate the spoken welcome message at session start. "
            "When None or empty, no welcome message is produced."
        ),
    )

    observer_mode: bool = Field(
        default=False,
        description=(
            "When True, the agent joins the room in a passive observer role "
            "and does not interact with participants."
        ),
    )

    skip_welcome_message: bool = Field(
        default=False,
        description=(
            "When True, suppresses the welcome message even if "
            "welcome_message_instructions is set. Allows operators to "
            "temporarily disable the greeting without clearing the instructions "
            "text. Has no effect when welcome_message_instructions is absent."
        ),
    )
