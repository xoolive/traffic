from functools import lru_cache
from pathlib import Path
from typing import Optional, Set

import pandas as pd

from ...basic.airways import Airways


class DDRRoutes(Airways):
    ddr_path: Optional[Path] = None
    name: str = "ddr_airways"

    @lru_cache()
    def _ipython_key_completions_(self) -> Set[str]:
        return set(self.data.route)

    @property
    def available(self) -> bool:
        return self.ddr_path is not None

    @property
    def data(self) -> pd.DataFrame:
        if self._data is None:
            msg = "Edit config file with NM directory"

            if self.ddr_path is None:
                raise RuntimeError(msg)

            route_file = next(self.ddr_path.glob("AIRAC_*.routes"), None)
            if route_file is None:
                raise RuntimeError(
                    f"No AIRAC*.routes file found in {self.ddr_path}"
                )

            from ....data import ddr_navaids

            assert ddr_navaids is not None
            columns = ["_", "route", "type", "_1", "_2", "navaid", "_3", "id"]
            self._data = (
                pd.read_csv(
                    route_file,
                    sep=";",
                    skiprows=1,
                    usecols=["route", "navaid", "id"],
                    names=columns,
                )
                .merge(ddr_navaids.data, left_on=["navaid"], right_on=["name"])
                .drop(columns=["name"])
            )

        return self._data
