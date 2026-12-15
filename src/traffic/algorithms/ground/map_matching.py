"""Map matching of surface trajectories on the taxiway network of an airport.

The most likely sequence of runway, taxiway and parking position segments is
found with a hidden Markov model and the Viterbi algorithm (Newson and Krumm,
2009):

- the hidden states are positions on the segments near each measured position;
- the emission probability decreases with the distance between the measured
  position and the segment;
- the transition probability decreases with the difference between the
  distance along the network and the straight-line distance between two
  consecutive measured positions.

The route then tells, for every point of the trajectory, which segments the
aircraft may be on (see :class:`~.kalman_taxiway.KalmanTaxiway`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import networkx as nx

import numpy as np
import numpy.typing as npt
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

if TYPE_CHECKING:
    from .graphs import AirportGraph

# a candidate state: (edge index, distance along the edge, distance to it)
Candidate = tuple[int, float, float]


@dataclass
class MatchedRoute:
    """The result of :meth:`TaxiwayNetwork.match`.

    :param edges: the indices of the edges on the route
    :param segments: for each pair of consecutive matched positions, the first
        and last indices of the trajectory, and the edges in between
    """

    edges: set[int]
    segments: list[tuple[int, int, set[int]]]


class TaxiwayNetwork:
    """The taxiway network of an airport, as a graph of projected lines.

    :param graph: an :class:`~.graphs.AirportGraph` (in WGS84 coordinates),
        whose projection is used for all distances
    """

    def __init__(self, graph: "AirportGraph") -> None:
        self.graph = nx.Graph()
        self.lines: list[LineString] = []
        self.ends: list[tuple[int, int]] = []
        self.aeroway: list[str | None] = []
        for u, v, data in graph.graph.edges(data=True):
            line = graph.project_shape(data["geometry"])
            start = graph.project_shape(Point(*graph.graph.nodes[u]["pos"]))
            # orient each line from u to v
            if Point(line.coords[0]).distance(start) > Point(
                line.coords[-1]
            ).distance(start):
                line = LineString(line.coords[::-1])
            if u == v or line.length == 0:
                continue
            self.lines.append(line)
            self.ends.append((u, v))
            self.aeroway.append(data.get("aeroway"))
            edge = self.graph.get_edge_data(u, v)
            if edge is None or edge["length"] > line.length:
                self.graph.add_edge(
                    u, v, length=line.length, eid=len(self.lines) - 1
                )
        self.tree = STRtree(self.lines)
        self._cache: dict[int, dict[int, float]] = {}

    def _distances(self, node: int) -> dict[int, float]:
        if node not in self._cache:
            self._cache[node] = nx.single_source_dijkstra_path_length(
                self.graph, node, cutoff=2000, weight="length"
            )
        return self._cache[node]

    def _end_distances(self, c: Candidate) -> tuple[tuple[int, float], ...]:
        edge, along, _ = c
        u, v = self.ends[edge]
        return ((u, along), (v, self.lines[edge].length - along))

    def _route_length(self, c1: Candidate, c2: Candidate) -> float:
        if c1[0] == c2[0]:
            return abs(c2[1] - c1[1])
        best = math.inf
        for n1, d1 in self._end_distances(c1):
            distances = self._distances(n1)
            for n2, d2 in self._end_distances(c2):
                if n2 in distances:
                    best = min(best, d1 + distances[n2] + d2)
        return best

    def _path_edges(self, c1: Candidate, c2: Candidate) -> set[int]:
        best: None | tuple[float, int, int] = None
        for n1, d1 in self._end_distances(c1):
            for n2, d2 in self._end_distances(c2):
                d = self._distances(n1).get(n2)
                if d is not None and (best is None or d1 + d + d2 < best[0]):
                    best = (d1 + d + d2, n1, n2)
        if best is None:
            return set()
        path = nx.shortest_path(self.graph, best[1], best[2], weight="length")
        return {self.graph[a][b]["eid"] for a, b in pairwise(path)}

    def match(
        self,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        step: float = 10.0,
        sigma: float = 10.0,
        beta: float = 15.0,
        radius: float = 40.0,
    ) -> MatchedRoute:
        """The most likely route for projected positions (NaN are ignored).

        :param step: positions closer than this (in m) to the previous one
            used are skipped
        :param sigma: the standard deviation of the measured positions around
            the lines (in m)
        :param beta: the scale (in m) of the difference between the distance
            along the network and the straight-line distance
        :param radius: the lines farther than this (in m) from a measured
            position are not candidates
        """
        valid = np.flatnonzero(~(np.isnan(x) | np.isnan(y)))
        observations: list[int] = []
        for i in valid:
            if not observations or (
                math.hypot(
                    x[i] - x[observations[-1]], y[i] - y[observations[-1]]
                )
                > step
            ):
                observations.append(int(i))
        if len(valid) and observations[-1] != valid[-1]:
            observations.append(int(valid[-1]))

        positions, candidates, indices = [], [], []
        for i in observations:
            point = Point(x[i], y[i])
            c: list[Candidate] = []
            for e in self.tree.query(point.buffer(radius)):
                line = self.lines[int(e)]
                d = line.distance(point)
                if d < radius:
                    c.append((int(e), line.project(point), d))
            if c:
                positions.append((x[i], y[i]))
                candidates.append(c)
                indices.append(i)
        if not candidates:
            return MatchedRoute(set(), [])

        # Viterbi, with log probabilities
        score = [-((d / sigma) ** 2) / 2 for *_, d in candidates[0]]
        backpointers = []
        for k in range(1, len(candidates)):
            straight = math.dist(positions[k - 1], positions[k])
            new_score, back = [], []
            for c2 in candidates[k]:
                best, arg = -math.inf, 0
                for j, c1 in enumerate(candidates[k - 1]):
                    r = self._route_length(c1, c2)
                    value = score[j] - abs(r - straight) / beta
                    if r < math.inf and value > best:
                        best, arg = value, j
                new_score.append(best - (c2[2] / sigma) ** 2 / 2)
                back.append(arg)
            score = new_score
            backpointers.append(back)

        j = int(np.argmax(score))
        sequence = [j]
        for back in reversed(backpointers):
            j = back[j]
            sequence.append(j)
        matched = [candidates[k][i] for k, i in enumerate(sequence[::-1])]

        edges = {c[0] for c in matched}
        segments = []
        for k, (c1, c2) in enumerate(pairwise(matched)):
            between = {c1[0], c2[0]}
            if c1[0] != c2[0]:
                between |= self._path_edges(c1, c2)
            edges |= between
            segments.append((indices[k], indices[k + 1], between))
        return MatchedRoute(edges, segments)

    def allowed_lines(
        self, route: MatchedRoute, n: int
    ) -> list[None | list[LineString]]:
        """For each index of the trajectory, the lines of the route around it
        (None outside the matched part)."""
        result: list[None | list[LineString]] = [None] * n
        for first, last, edges in route.segments:
            lines = [self.lines[e] for e in edges]
            for i in range(first, last + 1):
                current = result[i]
                result[i] = lines if current is None else current + lines
        return result
