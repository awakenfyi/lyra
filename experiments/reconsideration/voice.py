"""Replay paired 24 kHz PCM through a causal adapter at identical audio budgets."""
import argparse
import hashlib
import importlib
import json
import math
import re
import wave
from pathlib import Path

RATE = 24000
FRAME_MS = 80
FRAME_BYTES = RATE * FRAME_MS // 1000 * 2


def pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
                stream.getcomptype()) != (1, 2, RATE, "NONE"):
            raise ValueError(f"Expected mono PCM16 at {RATE} Hz: {path}")
        return stream.readframes(stream.getnframes())


def transcript_choice(text, choices):
    words = " ".join(re.findall(r"\w+", text.casefold()))
    hits = [key for key, aliases in choices.items() if words in
            {" ".join(re.findall(r"\w+", alias.casefold())) for alias in aliases}]
    return hits[0] if len(hits) == 1 else None


def replay(adapter, signal, budget, delay):
    pieces, events, trace = [], [], []
    first_audible = None
    adapter.reset()
    for end in range(FRAME_MS, budget + 1, FRAME_MS):
        start = (end - FRAME_MS) * RATE // 1000 * 2
        frame = signal[start:start+FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
        event = adapter.step(frame)
        if event.get("coherence") is not None:
            trace.append([end, event["coherence"]])
        release = end + delay
        if release > budget:
            continue
        piece = event["text"]
        rms = float(event["output_rms"])
        if not isinstance(piece, str) or not math.isfinite(rms) or rms < 0:
            raise ValueError("Adapter must return an incremental text piece and nonnegative RMS")
        if first_audible is None and rms >= 0.01:
            first_audible = release
        if piece:
            pieces.append(piece)
            events.append([release, piece])
    return {"text":"".join(pieces), "events":events, "first_audible_ms":first_audible,
            "frame_coherence":trace}


def run(manifest, adapter, delay):
    rows = []
    pairs = json.loads(manifest.read_text())
    if not pairs:
        raise ValueError("Empty manifest")
    ids = set()
    for p in pairs:
        if p["id"] in ids:
            raise ValueError("Duplicate pair id")
        ids.add(p["id"])
        budget, cue = p["budget_ms"], p["cue_ms"]
        if budget % FRAME_MS or not 0 < cue < budget or delay < 0 or delay % FRAME_MS:
            raise ValueError("Invalid audio budget, cue or release delay")
        clips = [pcm(manifest.parent / p[side]["wav"]) for side in ("a","b")]
        boundary = cue * RATE * 2 // 1000
        if any(len(c) <= boundary or len(c) > budget*RATE*2//1000 for c in clips):
            raise ValueError("Cue or budget falls outside the recorded stimulus")
        if clips[0][:boundary] != clips[1][:boundary] or clips[0] == clips[1]:
            raise ValueError("Pair must share exact pre-cue audio and differ afterward")
        for side, clip in zip(("a","b"), clips):
            arm = p[side]
            if not cue <= arm["turn_end_ms"] <= budget or arm["expected"] not in p["choices"]:
                raise ValueError("Invalid expected response or turn boundary")
            row = replay(adapter, clip, budget, delay)
            choice = transcript_choice(row["text"], p["choices"])
            first = row["first_audible_ms"]
            row.update(id=p["id"], side=side, expected=arm["expected"], choice=choice,
                       correct=choice == arm["expected"], stimulus_sha256=hashlib.sha256(clip).hexdigest(),
                       cue_ms=cue, budget_ms=budget, turn_end_ms=arm["turn_end_ms"],
                       premature=first is not None and first < arm["turn_end_ms"],
                       onset_minus_turn_end_ms=None if first is None else first-arm["turn_end_ms"])
            rows.append(row)
    return {"adapter":type(adapter).__name__, "release_delay_ms":delay,"arms":rows,
            "correct":sum(r["correct"] for r in rows), "premature":sum(r["premature"] for r in rows),
            "silent":sum(r["first_audible_ms"] is None for r in rows), "total":len(rows)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("adapter", help="Trusted local Python module:factory")
    cli.add_argument("output", type=Path)
    cli.add_argument("--release-delay-ms", type=int, default=0)
    args = cli.parse_args()
    mod, method = args.adapter.split(":")
    adapter = getattr(importlib.import_module(mod), method)()
    report = run(args.manifest, adapter, args.release_delay_ms)
    report["adapter"] = args.adapter
    payload = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x") as handle:
        handle.write(payload)
    print(f"{report['correct']}/{report['total']} correct; {report['premature']} early")


if __name__ == "__main__":
    main()
