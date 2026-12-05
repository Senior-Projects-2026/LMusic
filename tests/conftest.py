"""Shared pytest setup.

Tests marked `integration` need a running LM Studio server and are skipped
unless LMUSIC_INTEGRATION=1 is set:

    LMUSIC_INTEGRATION=1 pytest -m integration
"""

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: needs LM Studio running (LMUSIC_INTEGRATION=1)"
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get("LMUSIC_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="set LMUSIC_INTEGRATION=1 to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
