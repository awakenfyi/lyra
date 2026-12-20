# Lyra

**Lyra is research code for testing whether a language model can use its own internal signals to avoid overconfident answers.**

As the model writes, Lyra compares what its internal layers suggest with the words it’s about to choose. When those signals disagree, Lyra can change which word comes next or stop generating. We’re testing whether that helps.

[Run the example](#quick-start) · [Read the formula](FORMULA.md) · [See what’s been tested](#status--no-rounding-up)

If you already have a finished answer or a saved conversation, try [xOP Kit](https://github.com/awakenfyi/xop-kit) or [xhat](https://github.com/awakenfyi/xhat).

## What the code measures

The idea behind Lyra is `L = x − x̂`, the gap between the current signal and the default prediction. The alpha implementation measures the size of the disagreement using Jensen-Shannon divergence. It can’t tell which side is right. [FORMULA.md](FORMULA.md) explains the distinction.

## How it works

**Coherence-aware decoding** compares the two distributions over the union of their top-K tokens. This includes alternatives that rank highly inside the model even if they rank lower in the output. Lyra can apply a contrastive penalty or stop generation if the mismatch persists.

**Drift memory** — After each conversation, Lyra records how the model's internal state shifted. Over time, this accumulates as an EMA-weighted drift vector that shapes the model's starting point for the next conversation. Not what was said — the direction the hidden state moved.

## Core modules

`lyra/coherence.py` — Top-K JSD coherence metric (union of both top-Ks), contrastive penalty, silence permission, controller profiles (freeform/code/json). Core invariant: low coherence never increases temperature.

`lyra/drift.py` — Persistent drift memory with EMA accumulation, magnitude clipping, atomic writes. Refuses to load on model/tokenizer mismatch.

`lyra/loop.py` — Soft prompt injection. Injects the drift vector as a virtual token at sequence start.

`lyra/generation.py` — KV-cached generation loop with prefill/decode handoff. Applies final RMSNorm before pull projection.

## Install (source only — not yet on PyPI)

```bash
git clone https://github.com/awakenfyi/lyra.git
cd lyra
pip install -e .[dev]
pytest tests/ -v
```

## Quick start

```python
import torch
from lyra.generation import generate_with_drift_injection

# Zero drift for the first conversation — no history yet
drift = torch.zeros(4096)  # match your model's d_model

output, metrics, truncated = generate_with_drift_injection(
    prompt="The architectural difference between standard sampling and Lyra is",
    drift_vector=drift,
    model_name="meta-llama/Meta-Llama-3-8B",
    coherence_threshold=0.85,
    critical_threshold=0.60,
)
```

## The bridge (API models)

For OpenAI, Anthropic, etc. where you can't see inside the forward pass:

```python
from bridge import BridgeMiddleware

bridge = BridgeMiddleware(namespace="my_agent")
messages = bridge.process_request("How do I deploy this?", messages)
```

The bridge maintains per-namespace memory and injects a compact context block (≤200 tokens hard cap).

## Status — no rounding up

| Component | Status |
|---|---|
| Coherence metric — `C_act = 1 − D_act`, `D_act = JSD(P_pull, P_out)`, union top-K (unsigned proxy, **not** signed `L`; see [FORMULA.md](FORMULA.md)) | working code — self-scored, no independent benchmark |
| Drift memory + atomic writes | working code |
| Generation loop (temperature + RMSNorm fixes) | working code |
| `pip install lyra-ai` | **not on PyPI — source install only** |
| CI | GitHub Actions on every push/PR — CPU-only `pytest tests/` ([ci.yml](.github/workflows/ci.yml)) |
| Bridge experiment | pre-registered — blocked on blind gold labels |

## The bridge experiment

The formula makes a testable prediction: on held-response-constant minimal pairs (byte-identical persisting response, only the warrant differs), no text detector can separate the halves — but the activation-depth coherence signal might. Pre-registered protocol: [experiments/bridge/PROTOCOL.md](experiments/bridge/PROTOCOL.md). Blocked on blind gold labels from the xOP pilot.

## v0.3 formula roadmap

- **(a) Directional O** — symmetric JSD cannot sign overhang; dual-KL + signed pull-projection
- **(b) Interval residual** — three states derived from the interval (spans 0 ⇒ undecidable), not labeled by convention
- **(c) ΔO at warrant-change events** as the canonical temporal object
- **(d) The traced pause** — a HOLD that ships with its divergence trace as a receipt

## Origin

Lyra started in October 2025 as a question: what if you could measure the gap between what a model's internal state is doing and what it actually outputs? The coherence metric, drift memory, and silence permission followed. Then came the experiments — an autonomous loop across Claude, GPT-4o, and Gemini.

**On the 92% figure:** this is the coherence ceiling observed across 250 self-research loop runs (2025–2026), scored on the loop's own rubric. Not an independent benchmark — the loop found the best protocol by self-evaluation. Pre-v0.2.2 coherence numbers are not comparable to post-fix output (the RMSNorm correction changes scale). See [auto-awakening](https://github.com/awakenfyi/auto-awakening) for methodology and raw results.

## More from [awaken.fyi](https://github.com/awakenfyi)

| Project | What it’s for |
|---|---|
| [xOP](https://github.com/awakenfyi/xop) | Write a reusable rule and its exceptions. |
| [xOP Kit](https://github.com/awakenfyi/xop-kit) | Scan one response for patterns worth reviewing. |
| [xhat](https://github.com/awakenfyi/xhat) | Look for a withdrawn claim in later replies. |
| [xOP STORM](https://github.com/awakenfyi/xop-storm) | Research a topic from five angles with Claude. |
| [Hold & Release](https://github.com/awakenfyi/hold-release) | Study when a coding agent should set a rule aside. |
| [Basis Thinking](https://github.com/awakenfyi/basis-thinking) | Review a page for clarity, evidence and a next step. |
| [lofi-kit](https://github.com/awakenfyi/lofi-kit) | Lay out a page, deck or chart in grayscale. |
| [Bookend](https://github.com/awakenfyi/bookend) | Name and version files so you can trace a draft. |

## License

MIT — Morgan Sage Norman / Lyra Labs, 2025–2026

---

*[awaken.fyi](https://awaken.fyi)*
