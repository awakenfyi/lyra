"""Compare two voice runs with identical stimuli, cue positions, and listening budgets."""
import argparse
import json
from pathlib import Path
from statistics import median


def compare(left, right):
    def keyed(report):
        arms = report["arms"]
        out = {(r["id"], r["side"]): r for r in arms}
        if not out or len(out) != len(arms):
            raise ValueError("Empty report or duplicate arms")
        return out

    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys():
        raise ValueError("Different stimulus arms")
    wins = losses = 0
    for key in a:
        same = ("stimulus_sha256", "budget_ms", "cue_ms", "expected", "turn_end_ms")
        if any(a[key][k] != b[key][k] for k in same):
            raise ValueError(f"Unmatched stimulus or scoring conditions: {key}")
        wins += int(b[key]["correct"] and not a[key]["correct"])
        losses += int(a[key]["correct"] and not b[key]["correct"])

    def summary(report):
        arms = report["arms"]
        onset = [r["onset_minus_turn_end_ms"] for r in arms if r["first_audible_ms"] is not None]
        groups = {}
        for r in arms:
            groups.setdefault(r["side"], []).append(int(r["correct"]))
        return dict(adapter=report["adapter"], release_delay_ms=report["release_delay_ms"],
                    correct_by_arm={k:sum(v)/len(v) for k,v in groups.items()},
                    premature=sum(r["premature"] for r in arms), silent=len(arms)-len(onset),
                    median_onset_from_turn_end_ms=median(onset) if onset else None)

    return {"baseline":summary(left),"candidate":summary(right),"candidate_gains":wins,
            "candidate_regressions":losses,"arms":len(a)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(json.loads(args.baseline.read_text()),json.loads(args.candidate.read_text())),
                     indent=2))
