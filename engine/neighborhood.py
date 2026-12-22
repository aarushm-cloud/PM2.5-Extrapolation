"""Distance and agreement weighting for the Dallas pilot. All distances in km."""
import numpy as np

from config import LON_CORRECTION, IDW_POWER, IDW_SEARCH_RADIUS_DEG

RADIUS = IDW_SEARCH_RADIUS_DEG * 111

SCALE_KM = 5.0
MIN_MAD = 0.8
GAP_WEIGHT = 0.85


def distances(a, b):
    """Distances between two arrays of [latitude, longitude] pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 111 * np.hypot(a[:, None, 0] - b[:, 0],
                          (a[:, None, 1] - b[:, 1]) * LON_CORRECTION)


def estimate(values, km):
    """Broadcast over query points or times. Last axis indexes reporting peers.

    NaNs mean absent readings. Exclude the target *before* computing both the
    center and scale. Return NaN where there are no reporting peers.
    """
    x = np.asarray(values, float)
    usable = np.isfinite(x) & (x >= 0)
    empty = ~usable.any(axis=-1, keepdims=True)
    clean = np.where(empty, 0., np.where(usable, x, np.nan))
    center = np.nanmedian(clean, axis=-1, keepdims=True)
    dev = np.abs(clean - center)
    mad = np.nanmedian(dev, axis=-1, keepdims=True)
    agreement = 1 / (1 + (dev / (2 * np.maximum(MIN_MAD, mad))) ** 2)
    weights = np.exp(-np.asarray(km) / SCALE_KM) * np.where(usable, agreement, 0.)
    total = weights.sum(axis=-1)
    weighted = (weights * np.where(usable, x, 0.)).sum(axis=-1)
    return weighted / np.where(total > 0, total, np.nan)


def one_hour_gap(now_peers, previous_reading, previous_peers):
    """Only for a missing sensor with a valid observation exactly one hour ago.

    Never feed a gap estimate into another estimate or the public surface.
    """
    return np.maximum(0., now_peers + GAP_WEIGHT * (previous_reading - previous_peers))


def baseline(values, km):
    valid = np.isfinite(values)
    w = np.where(km <= RADIUS, np.maximum(km, 1.e-8) ** -IDW_POWER, 0.) * valid
    total = w.sum(axis=-1)
    peer_sum = np.nansum(values, axis=-1)
    mean = peer_sum / np.maximum(1, valid.sum(axis=-1))
    local = (np.nan_to_num(values) * w).sum(axis=-1) / np.where(total > 0, total, 1.)
    return np.where(valid.any(axis=-1), np.where(total > 0, local, mean), np.nan)
