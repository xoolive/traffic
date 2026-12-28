import importlib.util
from pathlib import Path
from typing import Any

import pytest

#: The cycle of X-Plane of the samples of traffic (2018-2019)
SAMPLES_XPLANE_CYCLE = "1901"


def pytest_configure(config: Any) -> None:
    # The navaids and airways of the samples (VOR, routes before the U
    # prefix was dropped in France): the cycle 1901 of [airac.xplane] when
    # configured, else the files bundled with traffic, not the latest cycle
    # configured on the machine the tests run on.
    from traffic.data.basic import airways, navaid

    def xplane_of_the_samples() -> tuple[Path, None | str]:
        from traffic import config as traffic_config
        from traffic.data.resolver.airac import read_config

        entry = read_config(traffic_config).get("xplane")
        cycles = entry.all() if entry is not None else {}
        if (path := cycles.get(SAMPLES_XPLANE_CYCLE)) is not None:
            return path, SAMPLES_XPLANE_CYCLE
        # the files bundled with traffic
        return Path(navaid.__file__).parent.parent / "navdata", None

    for module in (navaid, airways):
        setattr(module, "xplane_path", xplane_of_the_samples)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # onnxruntime has no wheels for Python 3.15 yet
    if importlib.util.find_spec("onnxruntime") is None:
        skip = pytest.mark.skip(reason="onnxruntime is not installed")
        for item in items:
            if item.name.endswith("MLHoldingDetection"):
                item.add_marker(skip)
