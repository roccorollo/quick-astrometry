"""QUAC matching pair: canonical modular implementation."""
from __future__ import annotations

# Import existing dependencies and shared routines explicitly.
from scipy.spatial import cKDTree
import numpy as np
from .definitions import MIN_MATCHES, QACError
from .matching_common import edges, refine_coarse_match

# Generate translation and star-pair hypotheses, preserving the established default matching order.
def coarse_match(sources: np.ndarray, refs: np.ndarray,
                 scale_range: tuple[float,float] = (0.75, 1.25),
                 seed_indices: np.ndarray | None = None,
                 source_limit: int = 80) -> tuple[np.ndarray,np.ndarray]:
    seed_refs = refs if seed_indices is None else refs[seed_indices]
    if len(seed_refs) < MIN_MATCHES or len(sources) < MIN_MATCHES:
        raise QACError("Fewer than eight detected or reference sources in the field")
    src = sources[:min(source_limit, len(sources))]
    ref = seed_refs[:min(180, len(seed_refs))]
    tree = cKDTree(ref)
    best_count, best_error, best_transformed = 0, np.inf, None

    def consider(transformed: np.ndarray):
        nonlocal best_count, best_error, best_transformed
        d, j = tree.query(transformed, distance_upper_bound=5.0)
        i = np.flatnonzero(np.isfinite(d))
        count = len(set(j[i]))
        if count > best_count or (count == best_count and count and np.median(d[i]) < best_error):
            best_count, best_error, best_transformed = count, np.median(d[i]), transformed.copy()

    # Translation voting quickly handles an existing nearly correct WCS.
    offsets = (ref[:100, None, :] - src[None, :min(source_limit,len(src)), :]).reshape(-1,2)
    bins = np.round(offsets/8).astype(int)
    _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    for bucket in np.argsort(counts)[-12:]:
        shift = np.median(offsets[inverse == bucket], axis=0)
        consider(src + shift)
    if best_count < max(MIN_MATCHES, min(len(src), len(ref))//4):
        # Pair hypotheses allow a shifted and rotated/scaled initial WCS.
        src_edges = edges(src, min(35,len(src)))
        ref_edges = edges(ref, min(65,len(ref)))
        for a,b in src_edges:
            sv = src[b] - src[a]
            z = complex(*sv)
            for p,q in ref_edges:
                rv = ref[q] - ref[p]
                factor = complex(*rv)/z
                if not scale_range[0] < abs(factor) < scale_range[1]:
                    continue
                transformed = np.column_stack((
                    factor.real*(src[:,0]-src[a,0]) - factor.imag*(src[:,1]-src[a,1]) + ref[p,0],
                    factor.imag*(src[:,0]-src[a,0]) + factor.real*(src[:,1]-src[a,1]) + ref[p,1]))
                consider(transformed)
    if best_count < MIN_MATCHES or best_transformed is None:
        raise QACError("Could not find a reliable catalogue pattern; check -c, -ps and the input image")
    return refine_coarse_match(sources, refs, ref, best_transformed)
