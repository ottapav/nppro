"""A released wheel is built without the functions that only the reference calls (pyproject.toml).

The tests that call them are skipped there; a build from the source runs them all.
"""

from collections.abc import Generator

import pytest

from nppro.core.jit import LeftOutError


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    try:
        return (yield)
    except LeftOutError as missing:
        pytest.skip(str(missing))
