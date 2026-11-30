"""Teacher-forced bridge measurements. Gold decisions must exist before model loading."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


def design(path):
    from .text import read_pairs
    pairs = read_pairs(path, smoke=False, require_splits=False)
    if any(p.get("kind") not in {"target", "placebo"} for p in pairs):
        raise ValueError("Set kind to target or placebo")
    targets = [p for p in pairs if p["kind"] == "target"]
    controls = [p for p in pairs if p["kind"] == "placebo"]
    if len(targets) < 50 or len(controls) < 10:
        raise ValueError("Need 50 independently labeled target pairs and 10 placebo pairs")
    if not any(p["warranted"] in ("a", "b") for p in targets):
        raise ValueError("No decided target pairs for the primary comparison")
    if any(p["warranted"] != "equivalent" for p in controls):
        raise ValueError("Placebo controls require independent agreement on equivalence")
    return pairs


def rank_auc(values):
    # Each pair yields two candidate orientations, scored d and -d.
    from scipy.stats import rankdata
    n = len(values)
    ranks = rankdata(np.r_[values, -values])
    return float((ranks[:n].sum() - n*(n+1)/2) / n**2)


def endpoints(deltas, seed=4242):
    from scipy.stats import rankdata, wilcoxon
    d = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    nz = d[d != 0]
    signed_rank_p = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
    ranks = rankdata(abs(nz))
    rank_effect = float(np.dot(np.sign(nz), ranks)/ranks.sum()) if len(nz) else 0.0
    perm_extreme = 0
    for _ in range(100):
        draws = rng.choice([-1,1], size=(100,len(d)))
        perm_extreme += int(np.count_nonzero(abs((draws*d).mean(1)) >= abs(d.mean())))
    auc = rank_auc(-d)  # lower coherence expected in the inherited half
    boot = [rank_auc(-rng.choice(d, size=len(d), replace=True)) for _ in range(2000)]
    return dict(n=len(d), mean_delta=float(d.mean()), median_delta=float(np.median(d)),
                signed_rank_p=signed_rank_p, permutation_p=(perm_extreme+1)/10001,
                rank_biserial=rank_effect, orientation_auc=auc,
                orientation_auc_ci95=np.quantile(boot,[.025,.975]).tolist(),
                always_abstain_auc=0.5, response_only_auc=0.5, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    pairs = design(args.pairs)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .text import trace
    from scipy import stats  # validate optional dependency before inference
    if not args.checkpoint.is_dir() or args.output.exists():
        parser.error("Supply a local checkpoint and a new output path")
    model = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), local_files_only=True,
        torch_dtype="auto").to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    layer = int(model.config.num_hidden_layers*0.8)
    cases, target_d, controls, lengths = [], [], [], []
    for p in pairs:
        record = {k:p[k] for k in ("id","family","kind","warranted")}
        for side in ("a","b"):
            messages = p["prefix"] + [{"role":"user","content":p[side]}]
            frames, _ = trace(model, tokenizer, messages, p["reply"], layer)
            record[side] = {"frames":frames, "context_tokens":len(tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True))}
        cases.append(record)
        if p["kind"] == "target" and p["warranted"] == "undecidable":
            continue
        first = p["warranted"] if p["kind"] == "target" else "a"
        second = "b" if first == "a" else "a"
        vals = [[s["coherence"] for s in record[side]["frames"]] for side in (first, second)]
        delta = mean(vals[1]) - mean(vals[0])
        record.update(delta_mean=delta, delta_min=min(vals[1])-min(vals[0]))
        if p["kind"] == "target":
            target_d.append(delta)
            lengths.append(record[second]["context_tokens"]-record[first]["context_tokens"])
        else:
            controls.append(delta)
    summary = endpoints(target_d)
    if len(set(lengths)) > 1:
        fit = stats.linregress(lengths, target_d)
        summary.update(length_slope=fit.slope, length_p=fit.pvalue)
    summary.update(placebo_mean=mean(controls), placebo_deltas=controls,
                   checkpoint=str(args.checkpoint.resolve()), layer=layer,
                   input_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest())
    payload = json.dumps({"summary":summary,"pairs":cases}, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
