"""Convex-hull based hard-max retrieval for 2D keys (append-only).

This is a toy reproduction of the geometric lookup idea from Percepta's blog.
Assumption(待验证): The blog's production HullKVCache uses more advanced data structures,
while this module demonstrates the same asymptotic behavior in a constrained setting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

Point = Tuple[float, float]


@dataclass
class HullKVCache:
    """Append-only upper hull for max dot-product queries.

    Supports points appended in non-decreasing x order. Query returns the point index
    maximizing dot(point, direction).
    """

    points: List[Point]
    hull: List[int]

    def __init__(self) -> None:
        self.points = []
        self.hull = []

    def _cross(self, i: int, j: int, k: int) -> float:
        x1, y1 = self.points[i]
        x2, y2 = self.points[j]
        x3, y3 = self.points[k]
        return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)

    def add(self, p: Point) -> int:
        idx = len(self.points)
        self.points.append(p)
        while len(self.hull) >= 2 and self._cross(self.hull[-2], self.hull[-1], idx) >= 0:
            self.hull.pop()
        self.hull.append(idx)
        return idx

    def _dot(self, i: int, q: Point) -> float:
        x, y = self.points[i]
        return x * q[0] + y * q[1]

    def argmax_dot(self, q: Point) -> int:
        if not self.hull:
            raise ValueError("empty hull")
        lo, hi = 0, len(self.hull) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            d1 = self._dot(self.hull[mid], q)
            d2 = self._dot(self.hull[mid + 1], q)
            if d2 >= d1:
                lo = mid + 1
            else:
                hi = mid
        return self.hull[lo]


class LinearKVCache:
    """Baseline O(n) max-dot retrieval."""

    def __init__(self) -> None:
        self.points: List[Point] = []

    def add(self, p: Point) -> int:
        self.points.append(p)
        return len(self.points) - 1

    def argmax_dot(self, q: Point) -> int:
        if not self.points:
            raise ValueError("empty cache")
        best_i = 0
        best_v = self.points[0][0] * q[0] + self.points[0][1] * q[1]
        for i in range(1, len(self.points)):
            x, y = self.points[i]
            v = x * q[0] + y * q[1]
            if v > best_v:
                best_i, best_v = i, v
        return best_i


def parabola_key(j: int) -> Point:
    """2D key used in the blog's technical note: k_j=(2j, -j^2)."""
    return (2.0 * j, -float(j * j))


def query_for_index(i: int) -> Point:
    """Direction q=(i,1) ideally selects key for j=i."""
    return (float(i), 1.0)


def lookup_values(
    cache: HullKVCache | LinearKVCache,
    values: Sequence[int],
    queries: Sequence[int],
) -> List[int]:
    for j in range(len(values)):
        cache.add(parabola_key(j))
    out = []
    for i in queries:
        idx = cache.argmax_dot(query_for_index(i))
        out.append(values[idx])
    return out
