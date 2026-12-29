"""M5.5: build frozen inputs, verify their provenance, reserve untouched geometry."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import build_split_dataset, file_digest, split_contract
from .worlds import generate_world_split


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def verified_meta(root: Path, contract):
    """An interrupted regeneration can leave old metadata or just one new NPZ."""
    split = contract["split"]
    try:
        meta = json.loads((root / f"{split}_meta.json").read_text(encoding="utf-8"))
        if (meta["contract"] != contract or meta["world_signatures"] != contract["layouts"]
                or meta["n_worlds"] != len(contract["world_seeds"])
                or meta["queries_per_state"] != contract["queries"]
                or meta["bounces"] != contract["bounces"]
                or meta["spp_per_batch"] != contract["spp_per_batch"]):
            return None
        for kind in ("data", "b3"):
            if file_digest(root / f"{split}_{kind}.npz") != meta["digests"][kind]:
                return None
        return meta
    except (OSError, KeyError, TypeError, ValueError):
        return None


def load_split(root: Path, meta):
    split = meta["split"]
    with np.load(root / f"{split}_data.npz") as pack, np.load(root / f"{split}_b3.npz") as graph:
        d, b = dict(pack), dict(graph)
    contract = meta["contract"]
    seeds, q, a = contract["world_seeds"], contract["queries"], contract["anchors"]
    if (not np.array_equal(np.repeat(seeds, 4*q), d["q_world_seed"])
            or b["neighbor"].shape != (4*len(seeds), a+q, contract["neighbors"] or a)
            or not np.array_equal(
                (np.repeat(np.arange(len(b["n_lights"])), b["n_lights"])[:, None] * q
                 + np.arange(q)).ravel(), d["l_q_row_idx"])
            or meta["superposition_max_err"] > 1e-5):
        raise ValueError(f"{split}: inconsistent world/light graph or superposition error")
    return d, b


def prepare_inputs(args, device):
    root = Path(args.work_dir)
    root.mkdir(parents=True, exist_ok=True)
    excluded, metas = [], {}
    for split, n in (("train", args.n_train), ("val", args.n_val),
                     ("test_id", args.n_test_id), ("test_ood", args.n_test_ood)):
        bounces, spp = (12, args.train_spp) if split == "train" else (16, args.eval_spp)
        worlds = generate_world_split(split, n, exclude_layouts=excluded)
        excluded.extend(w["layoutDescriptor"] for w in worlds)
        contract = split_contract(split, worlds, args.n_queries, bounces, spp, device,
                                  args.anchors, args.neighbors)
        meta = None if args.regen else verified_meta(root, contract)
        if meta is None:
            build_split_dataset(split, n, args.n_queries, bounces, spp, root, device,
                                collect_n2_samples=True, anchor_count=args.anchors,
                                neighbors=args.neighbors, worlds=worlds)
            meta = verified_meta(root, contract)
            if meta is None:
                raise RuntimeError(f"Failed to verify generated split: {split}")
        else:
            print(f"[cache] {split} contract and both NPZ digests match")
        for prior in metas.values():
            left, right = prior["pt_seed_range"], meta["pt_seed_range"]
            if (max(left[0], right[0]) < min(left[1], right[1])
                    or set(contract["layouts"]).intersection(prior["contract"]["layouts"])
                    or set(contract["world_seeds"]).intersection(prior["contract"]["world_seeds"])):
                raise ValueError(f"Split overlap {prior['split']} / {split}")
        if meta["world_families"] != [w["topologyFamily"] for w in worlds]:
            raise ValueError(f"Corrupt family labels for {split}")
        metas[split] = meta

    # Geometry and split identity only. No queries, observations, PT or scoring.
    # Neither reserve is a selectable evaluation target in the development CLI.
    reserve = {}
    for name in ("holdout_id", "holdout_ood"):
        worlds = generate_world_split(name, 64, exclude_layouts=excluded)
        excluded.extend(w["layoutDescriptor"] for w in worlds)
        reserve[name] = {
            "seeds": [w["worldSeed"] for w in worlds],
            "layouts": [w["layoutSignature"] for w in worlds],
            "sha256": hashlib.sha256(json.dumps(worlds, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        }
    write_json(root / "reserve.json", reserve)
    return metas, reserve
