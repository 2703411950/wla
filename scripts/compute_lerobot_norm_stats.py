#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def find_repos(root: Path):
    if (root / "meta").is_dir():
        return [root]
    repos = []
    for meta_dir in root.rglob("meta"):
        if meta_dir.is_dir():
            repos.append(meta_dir.parent)
    return sorted(set(repos))


def read_stats(repo: Path):
    stats_json = repo / "meta" / "stats.json"
    if stats_json.exists():
        with stats_json.open("r", encoding="utf-8") as f:
            stats = json.load(f)
        return {
            key: {"min": stats[key]["min"], "max": stats[key]["max"]}
            for key in ("action", "observation.state")
            if key in stats
        }

    episodes_stats = repo / "meta" / "episodes_stats.jsonl"
    if not episodes_stats.exists():
        raise FileNotFoundError(f"Missing meta/stats.json or meta/episodes_stats.jsonl in {repo}")

    merged = {}
    with episodes_stats.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            stats = item.get("stats", item)
            for key in ("action", "observation.state"):
                if key not in stats:
                    continue
                value = stats[key]
                local_min = np.asarray(value["min"], dtype=np.float64)
                local_max = np.asarray(value["max"], dtype=np.float64)
                if key not in merged:
                    merged[key] = {"min": local_min, "max": local_max}
                else:
                    merged[key]["min"] = np.minimum(merged[key]["min"], local_min)
                    merged[key]["max"] = np.maximum(merged[key]["max"], local_max)

    return merged


def merge_stats(repos):
    merged = {}
    for repo in repos:
        stats = read_stats(repo)
        for key, value in stats.items():
            local_min = np.asarray(value["min"], dtype=np.float64)
            local_max = np.asarray(value["max"], dtype=np.float64)
            if key not in merged:
                merged[key] = {"min": local_min, "max": local_max}
            else:
                merged[key]["min"] = np.minimum(merged[key]["min"], local_min)
                merged[key]["max"] = np.maximum(merged[key]["max"], local_max)
    return {
        key: {"min": value["min"].tolist(), "max": value["max"].tolist()}
        for key, value in merged.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", default="configs/custom_lerobot_norm_stats.json")
    parser.add_argument("--unnorm-key", default="custom_lerobot")
    args = parser.parse_args()

    repos = find_repos(Path(args.dataset_root).expanduser().resolve())
    if not repos:
        raise SystemExit(f"No LeRobot repos found under {args.dataset_root}")

    stats = merge_stats(repos)
    missing = {"action", "observation.state"} - set(stats)
    if missing:
        raise SystemExit(f"Missing stats for: {', '.join(sorted(missing))}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump({args.unnorm_key: stats}, f, indent=2)

    print(f"Wrote {output} from {len(repos)} LeRobot repo(s)")
    print(f"action_dim={len(stats['action']['min'])}, state_dim={len(stats['observation.state']['min'])}")


if __name__ == "__main__":
    main()
