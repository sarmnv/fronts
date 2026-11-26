"""Test tiering: slow tests are skipped unless --runslow is given.

Fast gate (default):   pytest tests/ -q          -- seconds, run on every edit
Full suite:            pytest tests/ -q --runslow -- includes the db-wide
                                              regressions that scale with db/
"""
import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="run slow tests (db-wide regressions)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
