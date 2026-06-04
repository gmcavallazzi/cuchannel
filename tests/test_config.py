"""Config validation."""
import pytest

from cuchannel.config import Config, validate_config


def test_invalid_mode_rejected():
    c = Config(); c.mode = "fast"
    with pytest.raises(ValueError):
        validate_config(c)


def test_valid_modes_accepted():
    for m in ("performance", "memory"):
        c = Config(); c.mode = m
        validate_config(c)
