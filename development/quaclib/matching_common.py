"""QUAC matching common: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from scipy.spatial import cKDTree
import numpy as np
from .definitions import MIN_MATCHES, MIN_SEED_SEPARATION

# Try the same ordered bright and progressively fainter reference subsets.
def magnitude_seed_groups(count: int, reference_limit: int = 180) -> list[tuple[int, int]]:
    """Try bright stars first, then wider and successively fainter groups."""
    groups = []
    for end in (min(80, reference_limit, count), min(reference_limit, count)):
        if end and (0, end) not in groups:
            groups.append((0, end))
    for start in range(min(80, reference_limit), count, reference_limit):
        end = min(start + reference_limit, count)
        if end - start >= MIN_MATCHES and (start, end) not in groups:
            groups.append((start, end))
    return groups


# Associate positions by distance while allowing each reference at most once.
def unique_matches(transformed: np.ndarray, refs: np.ndarray, radius: float) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    dist, idx = cKDTree(refs).query(transformed, distance_upper_bound=radius)
    source = np.flatnonzero(np.isfinite(dist))
    used = set(); pairs = []
    for i in source[np.argsort(dist[source])]:
        j = int(idx[i])
        if j not in used:
            used.add(j); pairs.append((int(i), j, float(dist[i])))
    if not pairs:
        return np.array([], int), np.array([], int), np.array([])
    return tuple(np.asarray(v, dtype=(float if k == 2 else int)) for k, v in
                 enumerate(zip(*pairs)))


# Build the bounded neighbour-pair sample used by the existing pair matcher.
def edges(xy: np.ndarray, count: int, neighbors: int = 5) -> list[tuple[int,int]]:
    xy = xy[:count]
    distances, indices = cKDTree(xy).query(xy, k=min(neighbors+1, len(xy)))
    result = []
    for i in range(len(xy)):
        for d, j in zip(np.atleast_1d(distances[i])[1:], np.atleast_1d(indices[i])[1:]):
            if d > MIN_SEED_SEPARATION:
                result.append((i, int(j)))
    return result


# Fit the existing orientation-preserving similarity model and apply it to arbitrary image positions.
def similarity_transform(left: np.ndarray, right: np.ndarray,
                         points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.column_stack((left[:,0], -left[:,1], np.ones(len(left)), np.zeros(len(left))))
    b = np.column_stack((left[:,1], left[:,0], np.zeros(len(left)), np.ones(len(left))))
    matrix = np.vstack((a,b))
    target = np.concatenate((right[:,0],right[:,1]))
    p = np.linalg.lstsq(matrix, target, rcond=None)[0]
    transformed = np.column_stack((p[0]*points[:,0]-p[1]*points[:,1]+p[2],
                                    p[1]*points[:,0]+p[0]*points[:,1]+p[3]))
    return transformed, p


# Refine either seed method using the same unique correspondences, similarity fit, and full-list rematch.
def refine_coarse_match(sources: np.ndarray, refs: np.ndarray, seed_refs: np.ndarray,
                        transformed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    si, ri, _ = unique_matches(transformed, seed_refs, 5.0)
    transformed, _ = similarity_transform(sources[si], seed_refs[ri], sources)
    si, ri, _ = unique_matches(transformed, refs, 5.0)
    return si, ri
