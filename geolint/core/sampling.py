"""
Spatially stratified random sampling for quick looks at very large datasets.

The data extent is split into a regular grid of strata (by bounding-box centre).
Each stratum receives a share of the sample proportional to its feature count
(largest-remainder rounding, so the sample size is exact), and features are drawn
at random without replacement inside each stratum. Null and empty geometries
form their own stratum so they are represented too.

The sample keeps the original row order, and the original row positions are
stored in ``sample.attrs['geolint_original_rows']``.
"""

import math
from typing import Dict, Tuple

import geopandas as gpd
import numpy as np
import shapely

DEFAULT_SEED = 0
ORIGINAL_ROWS_ATTR = 'geolint_original_rows'


def _grid_side(sample_size: int) -> int:
    """About ten sampled features per stratum, between 1x1 and 64x64 cells."""
    return int(min(64, max(1, round(math.sqrt(sample_size / 10.0)))))


def _strata(gdf: gpd.GeoDataFrame, side: int) -> np.ndarray:
    """Stratum id per row; -1 for null/empty geometries."""
    geoms = gdf.geometry.to_numpy()
    usable = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    strata = np.full(len(gdf), -1, dtype=np.int64)
    if not usable.any():
        return strata
    b = shapely.bounds(geoms[usable])
    cx = (b[:, 0] + b[:, 2]) / 2.0
    cy = (b[:, 1] + b[:, 3]) / 2.0
    minx, maxx = cx.min(), cx.max()
    miny, maxy = cy.min(), cy.max()
    w = (maxx - minx) or 1.0
    h = (maxy - miny) or 1.0
    ix = np.clip(((cx - minx) / w * side).astype(np.int64), 0, side - 1)
    iy = np.clip(((cy - miny) / h * side).astype(np.int64), 0, side - 1)
    strata[usable] = iy * side + ix
    return strata


def _allocate(counts: np.ndarray, n: int) -> np.ndarray:
    """Proportional allocation of ``n`` draws with largest-remainder rounding."""
    total = counts.sum()
    quota = counts * (n / total)
    alloc = np.floor(quota).astype(np.int64)
    short = n - int(alloc.sum())
    if short > 0:
        remainder = quota - alloc
        # Stable order: largest remainder first, ties by stratum order.
        order = np.argsort(-remainder, kind='stable')
        alloc[order[:short]] += 1
    return np.minimum(alloc, counts)


def stratified_sample(gdf: gpd.GeoDataFrame, n: int, *,
                      seed: int = DEFAULT_SEED) -> Tuple[gpd.GeoDataFrame, Dict]:
    """
    Draw a spatially stratified random sample of ``n`` features.

    Args:
        gdf: Full dataset.
        n: Sample size (must be >= 1).
        seed: Random seed (the default makes repeated runs reproducible).

    Returns:
        (sample_gdf, info) where info describes the sample. When ``n`` is at
        least the feature count, the data is returned unchanged with
        ``info['sampled'] = False``.
    """
    if n is None or int(n) < 1:
        raise ValueError("sample size must be a positive integer")
    n = int(n)
    population = len(gdf)
    info = {
        'sampled': False,
        'method': 'spatially stratified random',
        'population': population,
        'sample_size': population,
        'seed': seed,
        'strata': 0,
    }
    if n >= population:
        return gdf, info

    side = _grid_side(n)
    strata = _strata(gdf, side)
    ids, inverse, counts = np.unique(strata, return_inverse=True, return_counts=True)
    alloc = _allocate(counts, n)

    rng = np.random.default_rng(seed)
    chosen = []
    for k in range(len(ids)):
        if alloc[k] == 0:
            continue
        members = np.where(inverse == k)[0]
        chosen.append(rng.choice(members, size=int(alloc[k]), replace=False))
    positions = np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=np.int64)

    sample = gdf.iloc[positions].copy()
    sample.attrs[ORIGINAL_ROWS_ATTR] = [int(p) for p in positions]
    info.update({
        'sampled': True,
        'sample_size': int(len(positions)),
        'strata': int((counts > 0).sum()),
        'grid': [side, side],
    })
    return sample, info
