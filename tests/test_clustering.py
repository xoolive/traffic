from typing import Any, cast

import cartes.crs
import pytest

from traffic.core import Traffic
from traffic.data.samples import collections, get_sample

# projections are classes built by a metaclass, which ty does not follow
CH1903p: Any = cartes.crs.CH1903p


class StupidClustering:
    """Special Clustering just for a test without sklearn
    Dumb clustering assigning first flight to cluster 0,
    second to 1, etc.
    """

    def fit(self, X: Any) -> None:
        self.labels_ = [i % 2 for i, _ in enumerate(X.T)]

    def predict(self, X: Any) -> None:
        pass


@pytest.mark.slow
def test_clustering() -> None:
    switzerland = cast(Traffic, get_sample(collections, "switzerland"))
    between = switzerland.between("2018-08-01 12:00", "2018-08-01 14:00")

    assert between is not None

    smaller = cast(Traffic, between.assign_id().eval(max_workers=4))

    t_clustering = smaller.clustering(
        nb_samples=15,
        projection=CH1903p(),
        features=["x", "y"],
        clustering=StupidClustering(),  # type: ignore
    ).fit_predict()

    v1, v2 = (
        t_clustering.groupby(["cluster"])
        .agg({"flight_id": "nunique"})
        .flight_id
    )

    assert abs(v1 - v2) <= 1
