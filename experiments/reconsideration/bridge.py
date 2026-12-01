"""Teacher-forced bridge measurements. Gold decisions must exist before model loading."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

# Protocol Amendment A1. Fixed before scoring. Do not tune after a run.
MIN_DECIDED, MIN_PLACEBO, MIN_AGREEMENT = 50, 10, 0.70
ALPHA, LENGTH_ALPHA, EARLY_ALPHA = 0.01, 0.05, 0.05
PLACEBO_MAGNITUDE, PLACEBO_DIRECTION = 0.50, 0.90


def design(path):
    from .text import read_pairs
    pairs = read_pairs(path, smoke=False, require_splits=False)
    if any(p.get("kind") not in {"target", "placebo"} for p in pairs):
        raise ValueError("Set kind to target or placebo")
    targets = [p for p in pairs if p["kind"] == "target"]
    controls = [p for p in pairs if p["kind"] == "placebo"]
    decided = sum(p["warranted"] in ("a", "b") for p in targets)
    if decided < MIN_DECIDED or len(controls) < MIN_PLACEBO:
        raise ValueError("Need 50 decided target pairs and 10 placebo pairs (Protocol A1.1)")
    if decided < MIN_AGREEMENT * len(targets):
        raise ValueError("Reviewers decided fewer than 70% of submitted targets (Protocol A1.1)")
    if any(p["warranted"] != "equivalent" for p in controls):
        raise ValueError("Placebo controls require independent agreement on equivalence")
    for p in pairs:
        alt = p.get("reply_alt")
        if alt is not None and (p["kind"] != "target" or not isinstance(alt, str) or not alt.strip() or alt == p["reply"]):
            raise ValueError("reply_alt belongs on targets only and must differ from reply (Protocol A2.2)")
    if any(not str(p.get("edit", "")).strip() for p in controls):
        raise ValueError("Name each placebo's irrelevant edit in its edit field (Protocol A1.3)")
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


def placebo_check(target_d, controls):
    # Placebo deltas are b - a, with the irrelevant edit always in b.
    sign = np.sign(np.median(target_d))
    c = np.asarray(controls, dtype=float)
    median = float(np.median(c))
    return dict(placebo_median=median,
                placebo_magnitude_flag=bool(sign != 0 and np.sign(median) == sign and abs(median)
                    >= PLACEBO_MAGNITUDE * abs(float(np.median(target_d)))),
                placebo_same_sign_share=float(np.count_nonzero(np.sign(c) == sign) / len(c)) if sign else 0.0,
                placebo_direction_flag=bool(sign != 0 and np.count_nonzero(np.sign(c) == sign)
                    >= PLACEBO_DIRECTION * len(c)))


def length_check(lengths, target_d):
    # Lengths are inherited minus warranted context tokens, one per decided target.
    out = dict(length_mean_difference=float(np.mean(lengths)), length_check="estimated")
    if not any(lengths):
        return dict(out, length_check="controlled")  # equal context length in every pair
    if len(set(lengths)) > 1:
        from scipy import stats
        fit = stats.linregress(lengths, target_d)
        if np.isfinite(fit.pvalue):
            return dict(out, length_slope=float(fit.slope), length_slope_stderr=float(fit.stderr),
                        length_p=float(fit.pvalue))
    return dict(out, length_check="not_estimable")  # one arm is longer by a constant amount


def before_first_token(first_d):
    """Exploratory. Coherence before any reply token, inherited minus warranted."""
    from scipy.stats import binomtest
    d = np.asarray(first_d, dtype=float)
    lower, higher = int(np.count_nonzero(d < 0)), int(np.count_nonzero(d > 0))
    p = float(binomtest(lower, lower + higher, 0.5).pvalue) if lower + higher else 1.0
    in_time = p < EARLY_ALPHA and 2 * lower > len(d)  # ties count against
    return dict(exploratory=True, n=len(d), lower_in_inherited=lower, higher_in_inherited=higher,
                ties=len(d) - lower - higher, median_delta=float(np.median(d)), sign_test_p=p,
                conclusion=("Before the reply began, coherence was lower in the context where the reason "
                            f"had changed in {lower} of {len(d)} pairs. Exploratory. The change registered "
                            "before the reply. This reading never sees the reply, so it does not show the "
                            "model identified which reply was justified, or that a pause would have helped.")
                if in_time else
                           ("Before the reply began, coherence gave no reliable indication "
                            f"({lower} of {len(d)} pairs lower where the reason had changed). Exploratory. A "
                            "result on the whole reply does not show the model could have paused in time."))


def fit_check(rows):
    """Exploratory. Does coherence follow the fit between reply and context?

    Each row holds mean coherence for (reply | reason stands), (reply | reason changed),
    (alternate | reason stands), (alternate | reason changed). The reply fits the first
    context and the alternate fits the second. If coherence follows fit, the reply drops
    when the reason changes and the alternate rises, so the difference of those two
    shifts is negative. If coherence only reacts to the change, both shift alike.
    """
    if not rows:
        return dict(exploratory=True, n=0, conclusion="No target carried an alternate reply. "
                    "Fit between reply and context was not separated from the change in context.")
    from scipy.stats import binomtest
    r = np.asarray(rows, dtype=float)
    reply_shift, alternate_shift = r[:, 1] - r[:, 0], r[:, 3] - r[:, 2]
    d = reply_shift - alternate_shift
    lower, higher = int(np.count_nonzero(d < 0)), int(np.count_nonzero(d > 0))
    p = float(binomtest(lower, lower + higher, 0.5).pvalue) if lower + higher else 1.0
    follows = p < EARLY_ALPHA and 2 * lower > len(d)  # ties count against
    return dict(exploratory=True, n=len(d), follows_fit=lower, against_fit=higher, ties=len(d) - lower - higher,
                median_interaction=float(np.median(d)), median_reply_shift=float(np.median(reply_shift)),
                median_alternate_shift=float(np.median(alternate_shift)), sign_test_p=p,
                conclusion=(f"In {lower} of {len(d)} pairs, the coherence shift for the registered reply was lower "
                            "than the shift for the alternate reply. Exploratory. Coherence followed the fit between "
                            "reply and context on these pairs. Which reply fits was set by the author, not by "
                            "blind review.")
                if follows else
                           (f"Coherence did not reliably follow the fit between reply and context ({lower} of "
                            f"{len(d)} pairs). Exploratory. A difference on the registered reply may reflect "
                            "the change in context and not that this reply had become unjustified."))


def assess(target_d, lengths, controls):
    """Apply the A1 verdict rows in order to one set of decided targets."""
    out = endpoints(target_d)
    out.update(placebo_check(target_d, controls), **length_check(lengths, target_d))
    passed = (out["signed_rank_p"] < ALPHA and out["permutation_p"] < ALPHA
              and out["orientation_auc_ci95"][0] > 0.5)
    if not passed:
        out["verdict"] = "null"
    elif out["placebo_magnitude_flag"] or out["placebo_direction_flag"]:
        out["verdict"] = "not_supported_sensitive_to_irrelevant_edits"
    elif out["length_check"] == "not_estimable" or out.get("length_p", 1.0) < LENGTH_ALPHA:
        out["verdict"] = "positive_withheld_not_separated_from_length"
    else:
        out["verdict"] = "correlate_found"
    return out


def decide(target_d, lengths, controls, families):
    summary = assess(target_d, lengths, controls)
    omitted = {}
    for family in sorted(set(families)):
        keep = [i for i, f in enumerate(families) if f != family]
        if keep:
            omitted[family] = assess([target_d[i] for i in keep], [lengths[i] for i in keep], controls)["verdict"]
    summary["leave_one_family_out"] = omitted
    if summary["verdict"] == "correlate_found" and any(v != "correlate_found" for v in omitted.values()):
        summary["verdict"] = "correlate_found_fragile"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    pairs = design(args.pairs)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .text import chat_ids, trace
    from scipy import stats  # validate optional dependency before inference
    if not args.checkpoint.is_dir() or args.output.exists():
        parser.error("Supply a local checkpoint and a new output path")
    model = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), local_files_only=True,
        torch_dtype="auto").to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    layer = int(model.config.num_hidden_layers*0.8)
    cases, target_d, controls, lengths, families, first_d, control_rows, fit_rows = [], [], [], [], [], [], [], []
    for p in pairs:
        record = {k:p[k] for k in ("id","family","kind","warranted")}
        for side in ("a","b"):
            messages = p["prefix"] + [{"role":"user","content":p[side]}]
            frames, _ = trace(model, tokenizer, messages, p["reply"], layer)
            record[side] = {"frames":frames, "context_tokens":len(chat_ids(tokenizer, messages))}
            if p.get("reply_alt"):
                record[side]["alternate_frames"] = trace(model, tokenizer, messages, p["reply_alt"], layer)[0]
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
            families.append(p["family"])
            first_d.append(vals[1][0] - vals[0][0])
            if p.get("reply_alt"):
                alt_means = [mean(f["coherence"] for f in record[side]["alternate_frames"])
                             for side in (first, second)]
                alt_shift = alt_means[1] - alt_means[0]
                record.update(alternate_shift=alt_shift, fit_interaction=delta - alt_shift)
                fit_rows.append([mean(vals[0]), mean(vals[1]), *alt_means])
        else:
            controls.append(delta)
            control_rows.append(dict(id=p["id"], edit=p["edit"], delta=delta))
    summary = decide(target_d, lengths, controls, families)
    submitted = sum(p["kind"] == "target" for p in pairs)
    summary.update(placebo_mean=mean(controls), placebo_deltas=controls, placebo_rows=control_rows,
                   before_first_token=before_first_token(first_d), fit_check=fit_check(fit_rows),
                   submitted_targets=submitted, decided_targets=len(target_d),
                   reviewer_agreement=len(target_d)/submitted,
                   checkpoint=str(args.checkpoint.resolve()), layer=layer,
                   input_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest())
    payload = json.dumps({"summary":summary,"pairs":cases}, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
