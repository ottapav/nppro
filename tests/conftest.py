"""A released wheel is built without the functions that only the reference calls (pyproject.toml).

The tests that call them are skipped there; a build from the source runs them all.
"""

import os
import sys
from collections.abc import Generator
from pathlib import Path

import pytest

from nppro.core.jit import LeftOutError

# benchmarks/sweep.py --tests runs the suite with one setting changed: NPPRO_SCALE=NAME:factor
if "NPPRO_SCALE" in os.environ:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
    from sweep import change  # type: ignore[import-not-found]

    _name, _, _factor = os.environ["NPPRO_SCALE"].partition(":")
    change(_name, float(_factor))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    try:
        return (yield)
    except LeftOutError as missing:
        pytest.skip(str(missing))
