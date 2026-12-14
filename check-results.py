"""Verify the published aggregate metrics with Python's standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(ok, description):
    if not ok:
        raise ValueError(description)


def main():
    with (ROOT / "loss.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    check([int(r["step"]) for r in rows] == list(range(0, 1600, 200)), "sampling steps")
    check([int(r["epoch"]) for r in rows] == [1, 1, 2, 2, 3, 4, 4, 5], "epoch labels")
    for row in rows:
        for key in ("loss_disc", "loss_gen", "loss_fm", "loss_mel", "loss_kl"):
            check(math.isfinite(float(row[key])), key)
    trials = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    check([r["index_rate"] for r in trials] == [0, 0.3], "index settings")
    for trial in trials:
        check(trial["sample_rate"] == 40000, "sample rate")
        check(math.isclose(trial["seconds"], 14.98), "duration")
        check(trial["finite"] is True and 0 < trial["peak"] < 1, "amplitude")
    print(f"OK | {len(rows)} training samples | {len(trials)} validation summaries")


if __name__ == "__main__":
    main()
