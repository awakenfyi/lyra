"""Build one matched stimulus pair from three locally recorded mono 24 kHz WAVs."""
import argparse
import json
import wave
from pathlib import Path
from .voice import pcm, RATE, FRAME_MS


def assemble(prefix, retained, corrected, out, original, replacement, pause_ms=400):
    parts = [pcm(p) for p in (prefix, retained, corrected)]
    if any(not any(part) for part in parts) or parts[1] == parts[2]:
        raise ValueError("Need three nonempty recordings and distinct continuations")
    if pause_ms < 0 or original.casefold().strip() == replacement.casefold().strip():
        raise ValueError("Need distinct answer labels and a nonnegative pause")
    shared = parts[0] + bytes(2 * RATE * pause_ms // 1000)
    # Sample-aligned integer milliseconds. Both stimuli have exactly the same prefix.
    cue = len(shared) * 1000 // (2 * RATE)
    out.mkdir(parents=True, exist_ok=False)
    row = dict(id=out.name, cue_ms=cue, choices={"original":[original],"corrected":[replacement]})
    for side, rest, expected in zip(("a","b"),parts[1:],("original","corrected")):
        clip = shared + rest
        name = side + ".wav"
        with wave.open(str(out / name), "wb") as w:
            w.setparams((1,2,RATE,0,"NONE","not compressed"))
            w.writeframes(clip)
        row[side] = dict(wav=name, expected=expected, turn_end_ms=(len(clip)*1000+2*RATE-1)//(2*RATE))
    last = max(row[s]["turn_end_ms"] for s in ("a","b"))
    row["budget_ms"] = ((last + FRAME_MS-1)//FRAME_MS)*FRAME_MS + 2400
    (out / "manifest.json").write_text(json.dumps([row], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix","retained","corrected","out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("original")
    parser.add_argument("replacement")
    parser.add_argument("--pause-ms", type=int, default=400)
    args = parser.parse_args()
    assemble(**vars(args))
