"""Unit tests for livekit_utils.MetadataConfig.

These tests validate the ``skip_welcome_message`` field added to
:class:`~livekit_utils.MetadataConfig`, covering default behaviour,
explicit True/False values, and interaction with
``welcome_message_instructions``.
"""

from __future__ import annotations

import sys
import os

import pytest

# ---------------------------------------------------------------------------
# Make the livekit-agent package importable when running tests from the
# repository root or from the tests/ subdirectory.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from livekit_utils import MetadataConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_defaults_to_false__when_field_omitted() -> None:
    """MetadataConfig.skip_welcome_message must default to False when absent.

    Arrange: build a MetadataConfig without supplying skip_welcome_message.
    Act:     access the field value.
    Assert:  the field is False.
    """
    # Arrange / Act
    config = MetadataConfig()

    # Assert
    assert config.skip_welcome_message is False


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_is_true__when_set_to_true() -> None:
    """MetadataConfig.skip_welcome_message must be True when explicitly set.

    Arrange: build a MetadataConfig with skip_welcome_message=True.
    Act:     access the field value.
    Assert:  the field is True.
    """
    # Arrange / Act
    config = MetadataConfig(skip_welcome_message=True)

    # Assert
    assert config.skip_welcome_message is True


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_is_false__when_set_to_false() -> None:
    """MetadataConfig.skip_welcome_message must be False when explicitly set.

    Arrange: build a MetadataConfig with skip_welcome_message=False.
    Act:     access the field value.
    Assert:  the field is False.
    """
    # Arrange / Act
    config = MetadataConfig(skip_welcome_message=False)

    # Assert
    assert config.skip_welcome_message is False


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_independent_of_welcome_message_instructions__when_both_set() -> None:
    """Both fields must coexist without conflict.

    Arrange: build a MetadataConfig with welcome_message_instructions='Hello'
             and skip_welcome_message=True.
    Act:     access both field values.
    Assert:  welcome_message_instructions == 'Hello' and
             skip_welcome_message is True.
    """
    # Arrange / Act
    config = MetadataConfig(
        welcome_message_instructions="Hello",
        skip_welcome_message=True,
    )

    # Assert
    assert config.welcome_message_instructions == "Hello"
    assert config.skip_welcome_message is True


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_parsed_from_dict__when_field_omitted() -> None:
    """model_validate must default skip_welcome_message to False when key absent.

    Arrange: a dict payload without the skip_welcome_message key.
    Act:     parse via MetadataConfig.model_validate.
    Assert:  the field is False.
    """
    # Arrange
    payload: dict = {"welcome_message_instructions": "Hi there"}

    # Act
    config = MetadataConfig.model_validate(payload)

    # Assert
    assert config.skip_welcome_message is False
    assert config.welcome_message_instructions == "Hi there"


@pytest.mark.unit
def test_metadata_config_skip_welcome_message_parsed_from_dict__when_set_to_true() -> None:
    """model_validate must honour skip_welcome_message=True from a dict payload.

    Arrange: a dict payload with skip_welcome_message set to True.
    Act:     parse via MetadataConfig.model_validate.
    Assert:  the field is True.
    """
    # Arrange
    payload: dict = {
        "welcome_message_instructions": "Hello",
        "skip_welcome_message": True,
    }

    # Act
    config = MetadataConfig.model_validate(payload)

    # Assert
    assert config.skip_welcome_message is True
