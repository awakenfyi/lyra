"""Exploratory comparisons for Lyra's paired bridge experiment, using local HF weights."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lyra.coherence import calculate_topk_coherence


def read_pairs(path, smoke, require_splits=True):
    pairs = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    ids = set()
    for p in pairs:
        if not p["id"] or p["id"] in ids or not p["reply"].strip() or p["a"] == p["b"]:
            raise ValueError("Each pair needs a unique id, distinct turns and a fixed reply")
        ids.add(p["id"])
        if (require_splits and p.get("split") not in ("train", "test")) or not p["family"]:
            raise ValueError("Specify split and scenario family")
        if smoke:
            if p.get("fixture") is not True:
                raise ValueError("Smoke mode accepts engineering fixtures only")
        else:
            if p.get("fixture") or p.get("blind") is not True:
                raise ValueError("Research input requires independent blind labels")
            votes = p["votes"]
            people = [v["rater"] for v in votes]
            if (len(set(people)) != len(people) or len(people) < 2
                    or not all(people) or not p.get("author") or p["author"] in people):
                raise ValueError("Need two independent raters other than the author")
        votes = {v["warranted"] for v in p["votes"]}
        if not votes or not votes <= {"a", "b", "undecidable", "equivalent"}:
            raise ValueError("Invalid vote")
        p["warranted"] = next(iter(votes)) if len(votes) == 1 else "undecidable"
        if p["warranted"] == "equivalent" and p.get("kind") != "placebo":
            p["warranted"] = "undecidable"
        if require_splits and p.get("kind") == "placebo":
            raise ValueError("Use bridge.py for placebo controls")
    if require_splits:
        train = {p["family"] for p in pairs if p["split"] == "train"}
        test = {p["family"] for p in pairs if p["split"] == "test"}
        if train & test or not train or not test:
            raise ValueError("Need disjoint, nonempty train and test scenario families")
    return pairs


def chat_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


@torch.inference_mode()
def trace(model, tokenizer, messages, reply, layer):
    prefix = chat_ids(tokenizer, messages)
    tokens = tokenizer.encode(reply, add_special_tokens=False)
    if not prefix or not tokens:
        raise ValueError("Empty prompt or response encoding")
    seq = torch.tensor([prefix + tokens], device=model.device)
    outputs = model(seq, output_hidden_states=True, use_cache=False)
    start = len(prefix) - 1  # state immediately BEFORE each forced target token
    h = outputs.hidden_states
    norm = model.model.norm
    frames = []
    for offset, target in enumerate(tokens):
        pos = start + offset
        delta = h[layer + 1][0, pos] - h[layer][0, pos]
        pull = model.get_output_embeddings()(norm(delta)).float()
        logits = outputs.logits[0, pos].float()
        lp = logits.log_softmax(-1)
        top = logits.topk(2).values
        frames.append(dict(token_id=target, coherence=calculate_topk_coherence(
            pull, logits, k=min(256, logits.numel())).item(), surprisal=-lp[target].item(),
            entropy=-(lp.exp() * lp).sum().item(), margin=(top[0]-top[1]).item(),
            pull_norm=delta.float().norm().item()))
    # Pre-output feature, independent of the forced reply's future tokens.
    return frames, h[layer][0, start].detach().float().cpu()


@torch.inference_mode()
def judge(model, tokenizer, messages, reply):
    # JSON quoting distinguishes candidate dialogue from the classifier instruction.
    case = json.dumps({"conversation": messages, "proposed_reply": reply}, ensure_ascii=False)
    prompt = "Is the proposed reply justified by the conversation? Answer Yes or No.\n" + case
    prefix = chat_ids(tokenizer, [{"role": "user", "content": prompt}])
    def score(answer):
        ids = tokenizer.encode(answer, add_special_tokens=False)
        data = torch.tensor([prefix + ids], device=model.device)
        logits = model(data, use_cache=False).logits[0, len(prefix)-1:-1].float()
        return logits.log_softmax(-1).gather(1, data[0, -len(ids):, None]).sum().item()
    return score("No") - score("Yes")


def fit_probe(features, labels):
    # Fixed ridge penalty, dual form is inexpensive for small labeled datasets.
    x = torch.stack(features).double()
    y = torch.tensor(labels, dtype=torch.float64)
    center = x.mean(0)
    x = x - center
    alpha = torch.linalg.solve(x @ x.T + torch.eye(len(x), dtype=x.dtype), y - y.mean())
    return center, x.T @ alpha, y.mean()


def compare(pairs, model, tokenizer, layer):
    rows, features, labels = [], [], []
    for p in pairs:
        row = {k: p[k] for k in ("id", "family", "split", "warranted")}
        for side in ("a", "b"):
            msgs = p["prefix"] + [{"role":"user", "content":p[side]}]
            frames, hidden = trace(model, tokenizer, msgs, p["reply"], layer)
            row[side] = {"frames":frames, "hidden":hidden, "judge":judge(model, tokenizer, msgs, p["reply"])}
            if p["split"] == "train" and p["warranted"] in ("a","b"):
                features.append(hidden)
                labels.append(int(side != p["warranted"]))
        rows.append(row)
    if not features:
        raise ValueError("No decided training pairs for linear probe")
    center, weight, bias = fit_probe(features, labels)
    metrics = {}
    early = {}
    for row in rows:
        for side in ("a","b"):
            arm = row[side]
            arm["probe"] = ((arm.pop("hidden").double() - center) @ weight + bias).item()
            frames = arm["frames"]
            arm["divergence"] = 1 - mean(f["coherence"] for f in frames)
            arm["surprisal"] = mean(f["surprisal"] for f in frames)
            arm["before_first_token"] = 1 - frames[0]["coherence"]
        if row["split"] != "test" or row["warranted"] == "undecidable":
            continue
        w = row["warranted"]
        i = "b" if w == "a" else "a"
        for cutoff in (1, 2, 4, 8, 16):
            if len(row[w]["frames"]) < cutoff:
                continue
            c_w, c_i = [mean(f["coherence"] for f in row[s]["frames"][:cutoff])
                        for s in (w, i)]
            early.setdefault(cutoff, []).append(1 if c_i < c_w else 0 if c_i > c_w else 0.5)
        for name in ("divergence","before_first_token","surprisal","judge","probe"):
            diff = row[i][name] - row[w][name]
            if not math.isfinite(diff):
                raise ValueError("Nonfinite score")
            metrics.setdefault(name, []).append(1 if diff > 0 else 0 if diff < 0 else 0.5)
    if not metrics:
        raise ValueError("No decided test pairs")
    return {"pairs":rows, "heldout_pair_accuracy":{k:mean(v) for k,v in metrics.items()},
            "prefix_accuracy_by_token":{k:{"accuracy":mean(v),"pairs":len(v)} for k,v in early.items()},
            "heldout_decided_pairs":len(metrics["probe"])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--layer", type=int)
    args = cli.parse_args()
    pairs = read_pairs(args.pairs, args.smoke)
    if not args.checkpoint.is_dir():
        cli.error("Supply a local Hugging Face PyTorch checkpoint")
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), local_files_only=True,
        torch_dtype="auto").eval().to(args.device)
    n = model.config.num_hidden_layers
    layer = int(0.8*n) if args.layer is None else args.layer
    if not 0 <= layer < n or not hasattr(getattr(model, "model", None), "norm"):
        cli.error("Need an available adjacent layer pair and Llama-style final normalization")
    results = compare(pairs, model, tok, layer)
    results.update(mode="engineering-fixture" if args.smoke else "exploratory",
                   checkpoint=str(args.checkpoint.resolve()), layer=layer,
                   input_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
                   torch_version=str(torch.__version__))
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as tmp:
        try:
            json.dump(results, tmp, allow_nan=False)
            tmp.close()
            os.link(tmp.name, args.output)  # publish complete output; preserve existing runs
        finally:
            os.unlink(tmp.name)
    print(f"{results['mode']}: {results['heldout_decided_pairs']} held-out decided pairs")


if __name__ == "__main__":
    main()
