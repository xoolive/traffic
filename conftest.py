import importlib.util

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # onnxruntime has no wheels for Python 3.15 yet
    if importlib.util.find_spec("onnxruntime") is None:
        skip = pytest.mark.skip(reason="onnxruntime is not installed")
        for item in items:
            if item.name.endswith("MLHoldingDetection"):
                item.add_marker(skip)
