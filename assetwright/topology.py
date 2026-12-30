"""Read-only exact-XYZ-welded triangle edge diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, sqrt
from operator import index as integer_index
from typing import Any

Point = tuple[float, float, float]
Edge = tuple[int, int]


def _point3(raw: Sequence[float], vertex_index: int) -> Point:
    try:
        point = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"vertex {vertex_index} must contain three finite numbers") from exc
    if len(point) != 3 or not all(isfinite(value) for value in point):
        raise ValueError(f"vertex {vertex_index} must contain three finite numbers")
    return point[0], point[1], point[2]


def _bounds_diagonal(points: Sequence[Point]) -> float:
    if not points:
        return 0.0
    extent = tuple(
        max(point[axis] for point in points) - min(point[axis] for point in points)
        for axis in range(3)
    )
    return sqrt(sum(value * value for value in extent))


def mesh_topology(
    vertices: Sequence[Sequence[float]], triangles: Sequence[Sequence[int]]
) -> dict[str, Any]:
    """Report edge incidence after exact XYZ welding; never edits input geometry.

    ``boundary_groups`` is a deterministic list of vertex-connected boundary-edge
    components. Collapsed triangles are counted, but their non-self edge occurrences
    still contribute to incidence, matching Shotwright's hero-study score.
    """
    points = [_point3(vertex, position) for position, vertex in enumerate(vertices)]
    lookup: dict[Point, int] = {}
    welded_points: list[Point] = []
    remap: list[int] = []
    for point in points:
        welded = lookup.get(point)
        if welded is None:
            welded = len(welded_points)
            lookup[point] = welded
            welded_points.append(point)
        remap.append(welded)

    incidence: dict[Edge, int] = {}
    collapsed_triangles = 0
    self_edge_incidence = 0
    for triangle_number, triangle in enumerate(triangles):
        try:
            raw_indices = tuple(triangle)
            if len(raw_indices) != 3:
                raise ValueError
            indices = tuple(integer_index(value) for value in raw_indices)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"triangle {triangle_number} must contain three integer indices") from exc
        if any(value < 0 or value >= len(remap) for value in indices):
            raise ValueError(f"triangle {triangle_number} references a missing vertex")
        a, b, c = (remap[value] for value in indices)
        if a == b or b == c or c == a:
            collapsed_triangles += 1
        for left, right in ((a, b), (b, c), (c, a)):
            if left == right:
                self_edge_incidence += 1
                continue
            edge = (left, right) if left < right else (right, left)
            incidence[edge] = incidence.get(edge, 0) + 1

    boundary = sorted(edge for edge, count in incidence.items() if count == 1)
    edge_at_vertex: dict[int, list[Edge]] = {}
    for edge in boundary:
        edge_at_vertex.setdefault(edge[0], []).append(edge)
        edge_at_vertex.setdefault(edge[1], []).append(edge)

    overall_diagonal = _bounds_diagonal(welded_points)
    remaining = set(boundary)
    groups: list[dict[str, Any]] = []
    for seed in boundary:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        pending = [seed]
        group_edges: set[Edge] = set()
        group_vertices: set[int] = set()
        while pending:
            edge = pending.pop()
            group_edges.add(edge)
            for vertex in edge:
                if vertex in group_vertices:
                    continue
                group_vertices.add(vertex)
                for candidate in edge_at_vertex[vertex]:
                    if candidate in remaining:
                        remaining.remove(candidate)
                        pending.append(candidate)
        diagonal = _bounds_diagonal([welded_points[vertex] for vertex in group_vertices])
        relative = diagonal / overall_diagonal if overall_diagonal > 0 else 0.0
        groups.append({
            "edge_count": len(group_edges),
            "vertex_count": len(group_vertices),
            "aabb_diagonal": diagonal,
            "span_relative": relative,
        })

    return {
        "vertices": len(points),
        "unique_exact_xyz_vertices": len(welded_points),
        "triangles": len(triangles),
        "unique_edges": len(incidence),
        "boundary_edges": len(boundary),
        "nonmanifold_edges": sum(count > 2 for count in incidence.values()),
        "self_edge_incidence": self_edge_incidence,
        "collapsed_triangles": collapsed_triangles,
        "boundary_group_count": len(groups),
        "boundary_groups": groups,
        "largest_boundary_span_relative": max(
            (group["span_relative"] for group in groups), default=0.0
        ),
    }
