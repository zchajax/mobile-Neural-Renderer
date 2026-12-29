"""End-to-end replay smoke test. Run with --exe <path> against a built renderer."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from .capture_check import check_run
from .snapshot import build_maze_snapshot, build_snapshot, encode_snapshot
from .state import compute_world_key, load_manifest, load_state


def verify(exe: Path, root: Path, device: torch.device):
    def render(name, *args, reject=False):
        run = root / name
        cmd = [exe, "--headless", "--width", "641", "--height", "361", "--scale", "1",
               "--scene", "gilab", "--lab-calibrate", "--lab-dump", run, *args]
        p = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        if p.returncode != int(reject) or b"Validation Error" in p.stdout:
            raise RuntimeError(f"{cmd} exited {p.returncode}\n{p.stdout.decode(errors='replace')}")
        if reject:
            if json.loads((run / "manifest.json").read_bytes())["complete"] is not False:
                raise RuntimeError(f"{run}: failed capture published a manifest")
            return
        result = check_run(run, device)
        if not result["passed"]:
            raise RuntimeError(f"{name}: {result}")
        last = result["frames"][-1]
        print(f"[{name}] f{last['logicalFrame']} ID={last['geometry']['interiorIdMatchPct']:.3f}% "
              f"position_p99={last['geometry']['posP99Mm']:.4g}mm "
              f"D_relL2={last['direct']['nonShadowEdgeRelL2Pct']:.4g}%", flush=True)
        return run / load_manifest(run)["frames"][-1]["dir"] / "state.json"

    door = ["--lab-case", "door", "--lab-frame", "60"]
    canonical = load_state(render("door", *door))
    custom = load_state(render("custom", *door, "--cam", "1,0.75,0,4.5,85,9"))
    if (canonical["worldKey"] != custom["worldKey"] or canonical["viewKey"] == custom["viewKey"]
            or custom["camera"]["id"] != "custom"):
        raise RuntimeError("Camera override corrupted the world or did not change the view")
    render("door", *door, "--lab-capture", "61", reject=True)
    render("pan", "--lab-case", "pan", "--frames", "4", "--lab-capture", "0,3")
    maze = render("maze", "--lab-case", "maze", "--lab-frame", "0")
    cases = {"replay_maze": build_maze_snapshot(maze),
             "corridor": build_snapshot(40001, 0),
             "open": build_snapshot(40030, 2, light="L0"),
             "closed": build_snapshot(40030, 3, light="L0"),
             "both": build_snapshot(40002, 1),
             "black": build_snapshot(40002, 1, light="none")}
    for name, snap in cases.items():
        path = root / f"{name}.mnrgi"
        path.write_bytes(encode_snapshot(snap))
        replay = load_state(render(name, "--lab-snapshot", path))
        if (replay["worldKey"] != compute_world_key(dict(snap.state, schemaVersion=2))
                or len(replay["probes"]) != len(snap.state["probes"]) or not replay["historyReset"]):
            raise RuntimeError(f"{name}: snapshot changed during replay")
    broken = root / "damaged.mnrgi"
    broken.write_bytes((root / "both.mnrgi").read_bytes()[:-1])
    render("both", "--lab-snapshot", broken, reject=True)
    render("open", "--lab-snapshot", root / "open.mnrgi", "--lab-seed", "0", reject=True)
    print("[PASS] replay, camera, frame continuity, stale manifest and malformed snapshot controls")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--cpu", action="store_true", help="Use CPU for the independent ray reference")
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    with tempfile.TemporaryDirectory(prefix="mnr_gi_replay_") as root:
        verify(args.exe.resolve(strict=True), Path(root), device)


if __name__ == "__main__":
    main()
