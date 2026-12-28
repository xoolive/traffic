import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from dotenv import load_dotenv


def pytest_configure(config: Any) -> None:
    _log = logging.getLogger()
    _log.setLevel(logging.INFO)

    load_dotenv(Path(__file__).parent / "tests.env")

    # the open sources only, not the AIRAC data of the configuration file
    # of the machine the tests run on
    from traffic.data import resolver

    resolver._DEFAULT_RESOLVER = resolver.Resolver()  # type: ignore[attr-defined]


@pytest.fixture(scope="session")
def requires_network() -> None:
    """Skip tests requiring external services when offline."""
    try:
        response = httpx.get(
            "https://www.flightradar24.com/",
            headers={
                "user-agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                ),
                "accept": "text/html,application/xhtml+xml",
            },
            timeout=5.0,
            follow_redirects=True,
        )
        response.raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        pytest.skip(f"External network unavailable: {exc}")


#: the folders of $AIRAC_DATA renamed: tried when the former one is missing
RENAMED = {"sia_france": "other_aixm/france", "eaipchina": "other_aixm/china"}


def airac_path(relative: str) -> Path:
    """A path in the folder of the AIRAC data sets, ``$AIRAC_DATA`` (one
    sub-folder per source: ``faa_nasr/``, ``eurocontrol_aixm/AIRAC_2508/``,
    ``eurocontrol_ddr/``…): the test is skipped without it."""
    import os

    root = os.environ.get("AIRAC_DATA")
    if not root:
        pytest.skip("Set AIRAC_DATA (the folder of the AIRAC data sets)")
    path = Path(root).expanduser() / relative
    if not path.exists():
        # the former names of other_aixm/france and other_aixm/china
        for old, new in RENAMED.items():
            if relative == old or relative.startswith(f"{old}/"):
                moved = Path(root).expanduser() / (new + relative[len(old) :])
                if moved.exists():
                    return moved
        pytest.skip(f"{path} does not exist")
    return path


@pytest.fixture
def airac_data() -> Any:
    """``airac_data("eurocontrol_aixm/AIRAC_2508")``: see ``airac_path``."""
    return airac_path


#: the EUROCONTROL cycle of the flight information regions of the tests
FIR_CYCLE = "eurocontrol_aixm/AIRAC_2508"


@pytest.fixture(scope="session")
def fir() -> Any:
    """``fir("LFBB")``: a flight information region, from the AIXM data set
    of EUROCONTROL (``$AIRAC_DATA/eurocontrol_aixm/AIRAC_2508``) read by
    the resolver; the test is skipped without it."""
    from functools import lru_cache

    from traffic.data import airspaces, resolver

    path = airac_path(FIR_CYCLE)
    aixm = resolver.Resolver(providers=[]).eurocontrol(aixm=path)

    @lru_cache()
    def get(designator: str) -> Any:
        # the airspaces of this resolver, not of the default one
        default = resolver._DEFAULT_RESOLVER  # type: ignore[attr-defined]
        resolver._DEFAULT_RESOLVER = aixm  # type: ignore[attr-defined]
        try:
            return airspaces.get(
                designator, source="eurocontrol_aixm", type_="FIR"
            )
        finally:
            resolver._DEFAULT_RESOLVER = default  # type: ignore[attr-defined]

    return get
