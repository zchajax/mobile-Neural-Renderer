"""M5.5 leakage of one outside light into a geometrically sealed room."""

from __future__ import annotations

import numpy as np

from .evaluate import LUMA_WEIGHTS


_PAIR_KEYS = ("world_idx", "world_seed", "closed_state", "open_state", "light_id")
_MIN_OPEN_Y = 1e-9  # Absolute linear-Y floor, never a replacement denominator.
_TOP = 10


def _validate(d: dict, t_unit: np.ndarray) -> dict:
    data = dict(d, t_unit=t_unit)
    nq, nl = np.size(data["q_world_idx"]), np.size(data["l_q_row_idx"])
    for name in ("q_world_idx", "q_world_seed", "q_state_idx", "q_local_qidx",
                 "q_pair_state", "q_pair_light", "q_room_id", "l_q_row_idx", "l_light_idx"):
        a = np.asarray(data[name])
        n = nq if name.startswith("q_") else nl
        lower = -1 if name in ("q_pair_state", "q_pair_light", "q_room_id") else 0
        if a.shape != (n,) or a.dtype.kind not in "iu" or np.any(a < lower):
            raise ValueError(f"Invalid {name}: expected {n} integer IDs >= {lower}")
        data[name] = a

    q = data["l_q_row_idx"]
    if np.any(q >= nq):
        raise ValueError("l_q_row_idx outside query table")
    for key in ("world_idx", "state_idx"):
        if "l_" + key in data and not np.array_equal(data["l_" + key], data["q_" + key][q]):
            raise ValueError(f"l_{key} inconsistent with l_q_row_idx")
    if not np.array_equal(data["q_pair_state"] >= 0, data["q_pair_light"] >= 0):
        raise ValueError("q_pair_state and q_pair_light must be set together")
    if np.any(data["q_pair_state"] == data["q_state_idx"]):
        raise ValueError("A state cannot be paired with itself")

    for name in ("t_unit", "l_T_A", "l_T_B", "l_D_unit", "l_intensity", "q_area_w"):
        a = np.asarray(data[name])
        shape = (nq,) if name == "q_area_w" else (nl,) if name == "l_D_unit" else (nl, 3)
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError(f"Invalid {name}: expected finite nonnegative array of shape {shape}")
        data[name] = a.astype(np.float64, copy=False)
    if np.any(data["q_area_w"] == 0):
        raise ValueError("q_area_w must be positive")
    return data


def _index(name: str, *columns: np.ndarray) -> dict:
    rows = {key: i for i, key in enumerate(zip(*(c.tolist() for c in columns)))}
    if len(rows) != len(columns[0]):
        raise ValueError(f"Ambiguous duplicate {name} key")
    return rows


def _stats(y: np.ndarray, pct: np.ndarray, weights: np.ndarray) -> dict:
    p95, p99 = map(float, np.percentile(y, [95, 99])) if y.size else (None, None)
    above = pct > 1.0
    return {
        "n_points": int(y.size),
        "mean_Y": float(y.mean()) if y.size else None,
        "p95_Y": p95, "p99_Y": p99, "max_Y": float(y.max()) if y.size else None,
        "mean_pct": float(pct.mean()) if pct.size else None,
        "p95_pct": float(np.percentile(pct, 95)) if pct.size else None,
        "max_pct": float(pct.max()) if pct.size else None,
        "n_above_1pct": int(above.sum()) if pct.size else None,
        "frac_above_1pct": float(above.mean()) if pct.size else None,
        "area_frac_above_1pct": float(weights[above].sum() / weights.sum()) if pct.size else None,
    }


@np.errstate(over="raise", invalid="raise", divide="raise")
def paired_leakage(d: dict, t_unit: np.ndarray) -> dict:
    """Score total indirect unit transfer [light rows, RGB], before intensity.

    Register one ``closures`` row (world_idx, world_seed, closed_state,
    open_state, light_id, room_id) per *expected* room, independent of sampling.
    Tag all rows of a geometric closure (even exterior) with q_pair_state
    and q_pair_light, both -1 elsewhere. Only q_room_id > 0 is verified
    interior. There is no inference from q_is_zero_energy or state numbers.
    A region is (world, closed state, open state, stable light ID, room).
    Its denominator is the arithmetic mean of open PT Y (A/B averaged)
    at exactly its closed local query IDs. Neither D nor another lamp enters
    the ratio. Both open batch means must exceed 1e-9 and no paired point
    may be black in both. ``pass`` requires completeness and all P95s < 1%.

    ``regions`` includes incomplete rooms with reasons and null percentages.
    ``n_points`` counts matched, verified-black closed points, even for weak
    open references. ``coverage`` distinguishes requested and scored points;
    ``aggregate`` pools only complete rooms, after local normalization. Y is
    linear luminance, fractions are 0..1 (area uses closed q_area_w), pct is
    0..100 or higher. ``worst_region`` ranks by P95, ``worst_records`` by
    individual percentage. Malformed arrays or ambiguous keys raise ValueError.
    """
    d = _validate(d, t_unit)
    world, seed, state = d["q_world_idx"], d["q_world_seed"], d["q_state_idx"]
    local, room = d["q_local_qidx"], d["q_room_id"]
    target, lamp = d["q_pair_state"], d["q_pair_light"]
    q, lid, intensity = d["l_q_row_idx"], d["l_light_idx"], d["l_intensity"]
    a, b = d["l_T_A"], d["l_T_B"]
    zero = (a == 0).all(axis=1) & (b == 0).all(axis=1) & (d["l_D_unit"] == 0)
    q_index = _index("query", world, seed, state, local)
    l_index = _index("light", q, lid)

    # Never infer the expected set from observed labels: a missing back room
    # must block promotion even if the entire entry hall is perfectly dark.
    registry = np.asarray(d["closures"])
    if (registry.ndim != 2 or registry.shape[1] != 6 or registry.dtype.kind not in "iu"
            or (registry < 0).any() or (registry[:, -1] == 0).any()
            or (registry[:, 2] == registry[:, 3]).any()):
        raise ValueError("Invalid closure registry")
    groups = {tuple(row): [] for row in registry.tolist()}
    if len(groups) != len(registry):
        raise ValueError("Duplicate closure")
    pairs = {key[:-1] for key in groups}
    for i in np.flatnonzero(target >= 0):
        key = tuple(int(x[i]) for x in (world, seed, state, target, lamp))
        if key not in pairs or (room[i] > 0 and key + (int(room[i]),) not in groups):
            raise ValueError("Query does not match a declared closure")
        if room[i] > 0:
            groups[key + (int(room[i]),)].append(int(i))
    empty = pairs - {k[:-1] for k, indices in groups.items() if indices}

    regions, records, scored = [], [], []
    incomplete_pairs = empty.copy()
    for key, indices in sorted(groups.items()):
        wi, ws, _, opened, light, _ = key
        identity = dict(zip((*_PAIR_KEYS, "room_id"), key))
        indices.sort(key=local.__getitem__)
        other = [q_index.get((wi, ws, opened, int(local[i])), -1) for i in indices]
        c = np.array([l_index.get((i, light), -1) for i in indices], dtype=np.int64)
        o = np.array([l_index.get((i, light), -1) for i in other], dtype=np.int64)
        matched = (c >= 0) & (o >= 0)
        c, o = c[matched], o[matched]
        if np.any(lamp[q[o]] == light):
            raise ValueError("Paired open state is itself marked closed for this light")
        black = zero[c]
        c, o = c[black], o[black]
        y = (d["t_unit"][c] * intensity[c]) @ LUMA_WEIGHTS
        ya = (a[o] * intensity[o]) @ LUMA_WEIGHTS
        yb = (b[o] * intensity[o]) @ LUMA_WEIGHTS
        ref = 0.5 * ya + 0.5 * yb
        mean_a = float(ya.mean()) if ya.size else None
        mean_b = float(yb.mean()) if yb.size else None
        scale = float(ref.mean()) if ref.size else None
        weights = d["q_area_w"][q[c]]

        issues = []
        if not matched.all():
            issues.append("missing_query_or_light")
        if not black.all():
            issues.append("nonzero_closed_reference")
        if not y.size:
            issues.append("empty_region")
        elif np.any(~intensity[c].any(axis=1)):
            issues.append("inactive_closed_light")
        if ref.size and min(mean_a, mean_b) <= _MIN_OPEN_Y:
            issues.append("weak_open_reference")
        elif np.any(ref == 0):
            issues.append("ambiguous_black_open_point")

        pct = np.empty(0)
        if issues:
            incomplete_pairs.add(key[:-1])
        else:
            pct = (y / scale) * 100.0
            scored.append((y, pct, weights))
            for j in np.argsort(-pct, kind="stable")[:_TOP]:
                records.append({
                    **identity, "local_qidx": int(local[q[c[j]]]),
                    "Y": float(y[j]), "open_Y": float(ref[j]),
                    "open_mean_Y": scale, "pct": float(pct[j]),
                })
        stats = _stats(y, pct, weights)
        regions.append({
            **identity, **stats, "open_mean_Y": scale,
            "open_mean_A_Y": mean_a, "open_mean_B_Y": mean_b,
            "n_expected": len(indices), "n_missing": int((~matched).sum()),
            "n_nonzero_closed": int((~black).sum()), "n_black_open": int((ref == 0).sum()),
            "issues": issues, "complete": not issues,
            "pass": not issues and stats["p95_pct"] < 1.0,
        })

    valid = [r for r in regions if r["complete"]]
    worst = max(valid, key=lambda r: r["p95_pct"], default=None)
    complete = bool(regions) and not incomplete_pairs
    pooled = [np.concatenate(xs) for xs in zip(*scored)] if scored else [np.empty(0)] * 3
    aggregate = _stats(*pooled)
    expected = (target >= 0) & (room > 0)
    n_expected = int(expected.sum())
    area_fraction = None
    if n_expected:
        area_fraction = 1.0 if aggregate["n_points"] == n_expected else float(
            pooled[2].sum() / d["q_area_w"][expected].sum()
        )
    return {
        "pass": complete and worst["p95_pct"] < 1.0, "complete": complete,
        "worst_p95_pct": worst["p95_pct"] if worst else None,
        "max_pct": aggregate["max_pct"], "worst_region": worst,
        "worst_records": sorted(records, key=lambda r: -r["pct"])[:_TOP],
        "n_regions": len(regions), "n_points": sum(r["n_points"] for r in regions),
        "coverage": {
            "n_pairs": len(pairs), "n_complete_pairs": len(pairs - incomplete_pairs),
            "empty_pairs": [dict(zip(_PAIR_KEYS, k)) for k in sorted(empty)],
            "n_expected_points": n_expected, "n_scored_points": aggregate["n_points"],
            "n_scored_regions": len(valid),
            "point_fraction": aggregate["n_points"] / n_expected if n_expected else None,
            "area_fraction": area_fraction,
            "n_excluded_black_rows": int((zero & ((room[q] <= 0) | (lamp[q] != lid))).sum()),
        },
        "aggregate": aggregate, "regions": regions,
    }
