import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))   # make legacy_reference importable


@pytest.fixture(params=[4, 7, 16], ids=lambda d: f"d={d}")
def d(request):
    return request.param
