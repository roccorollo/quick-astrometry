"""QUAC matching triangle: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from itertools import combinations, permutations
from scipy.spatial import cKDTree
import numpy as np
from .definitions import (
    MIN_MATCHES, MIN_SEED_SEPARATION, QACError, TRIANGLE_BRIGHT_LIMIT, TRIANGLE_MAX_CANDIDATES,
    TRIANGLE_MIN_AREA_RATIO, TRIANGLE_NEIGHBORS, TRIANGLE_PERMUTATIONS, TRIANGLE_RATIO_TOLERANCE
)
from .matching_common import refine_coarse_match, similarity_transform

# Index local and bright-star triangles by their two shortest side lengths divided by the longest.
def triangle_features(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(points)
    if count < 3:
        return np.empty((0, 2)), np.empty((0, 3), dtype=int)
    triangles = set(combinations(range(min(count, TRIANGLE_BRIGHT_LIMIT)), 3))
    neighbors = cKDTree(points).query(points, k=min(count, TRIANGLE_NEIGHBORS+1))[1]
    # Local triangles limit growth; the small global bright subset also tolerates differing neighbour lists.
    for anchor, nearby in enumerate(neighbors):
        others = [int(index) for index in nearby if index != anchor]
        for first, second in combinations(others, 2):
            triangles.add(tuple(sorted((anchor, first, second))))
    vertices = np.asarray(sorted(triangles), dtype=int).reshape(-1, 3)
    xy = points[vertices]
    opposite = np.linalg.norm(xy[:, [1, 2, 0]]-xy[:, [2, 0, 1]], axis=2)
    sides = np.sort(opposite, axis=1)
    first, second = xy[:, 1]-xy[:, 0], xy[:, 2]-xy[:, 0]
    area = np.abs(first[:, 0]*second[:, 1]-first[:, 1]*second[:, 0])
    # Reject unresolved sides and nearly collinear shapes before normalizing or fitting a transform.
    good = ((sides[:, 0] > MIN_SEED_SEPARATION) &
            (area > TRIANGLE_MIN_AREA_RATIO*sides[:, 2]**2))
    opposite, sides, vertices = opposite[good], sides[good], vertices[good]
    order = np.argsort(opposite, axis=1, kind='stable')
    vertices = np.take_along_axis(vertices, order, axis=1)
    return sides[:, :2]/sides[:, 2, None], vertices


# Use triangle shape candidates to seed the same global unique-match verification as pair matching.
def triangle_match(sources: np.ndarray, refs: np.ndarray,
                   scale_range: tuple[float,float] = (0.75, 1.25),
                   seed_indices: np.ndarray | None = None,
                   source_limit: int = 80) -> tuple[np.ndarray, np.ndarray]:
    seed_refs = refs if seed_indices is None else refs[seed_indices]
    if len(seed_refs) < MIN_MATCHES or len(sources) < MIN_MATCHES:
        raise QACError('Fewer than eight detected or reference sources in the field')
    src, ref = sources[:source_limit], seed_refs[:180]
    if not np.isfinite(src).all() or not np.isfinite(ref).all():
        raise QACError('Triangle matching requires finite source and reference coordinates')
    source_features, source_triangles = triangle_features(src)
    reference_features, reference_triangles = triangle_features(ref)
    if not len(source_features) or not len(reference_features):
        raise QACError('No usable non-collinear stellar triangles')
    # Keep a deterministic, bounded list of similar shapes; no pair-matcher fallback obscures the choice.
    distances, indices = cKDTree(reference_features).query(
        source_features, k=3, distance_upper_bound=TRIANGLE_RATIO_TOLERANCE)
    source_rows, ranks = np.nonzero(np.isfinite(distances))
    order = np.argsort(distances[source_rows, ranks], kind='stable')[:TRIANGLE_MAX_CANDIDATES]
    tree = cKDTree(ref)
    best_count, best_error, best_transformed = 0, np.inf, None
    for candidate in order:
        left = src[source_triangles[source_rows[candidate]]]
        right = ref[reference_triangles[indices[source_rows[candidate], ranks[candidate]]]]
        # Vertex permutations handle equal-sided shapes; reflection remains controlled by the existing flip modes.
        for permutation in TRIANGLE_PERMUTATIONS:
            target = right[list(permutation)]
            transformed_triangle, parameters = similarity_transform(left, target, left)
            if not scale_range[0] < np.hypot(parameters[0], parameters[1]) < scale_range[1]:
                continue
            if np.max(np.linalg.norm(transformed_triangle-target, axis=1)) > 5.:
                continue
            p = parameters
            transformed = np.column_stack((p[0]*src[:,0]-p[1]*src[:,1]+p[2],
                                            p[1]*src[:,0]+p[0]*src[:,1]+p[3]))
            distances_to_refs, nearest = tree.query(transformed, distance_upper_bound=5.)
            matched = np.isfinite(distances_to_refs)
            count = len(set(nearest[matched]))
            error = float(np.median(distances_to_refs[matched])) if count else np.inf
            if count > best_count or (count == best_count and error < best_error):
                best_count, best_error, best_transformed = count, error, transformed
    if best_count < MIN_MATCHES or best_transformed is None:
        raise QACError('Could not find a reliable catalogue triangle pattern; check -c, -ps and the input image')
    return refine_coarse_match(sources, refs, ref, best_transformed)
