"""Local Moshi full-duplex baseline for the voice replay API (original Moshi architecture)."""
import os

def build():
    return _build(False)


def build_lyra():
    return _build(True)


class FrameMonitor:
    """Measure the selected temporal block update before the text stream samples."""
    def __init__(self, lm, intervene):
        import torch
        self.lm = lm
        self.intervene = intervene
        self.threshold = 0.85
        self.current = None
        self.delta = torch.zeros_like(lm.text_linear.weight[0])
        layers = lm.transformer.layers
        self.hook = layers[int(0.8 * len(layers))].register_forward_hook(self.capture)

    def capture(self, block, inputs, output):
        # A persistent device buffer also updates when a captured CUDA graph replays.
        self.delta.copy_((output - inputs[0])[0, -1])

    def before_sample(self, logits):
        from lyra.coherence import calculate_topk_coherence, apply_contrastive_penalty
        vector = self.delta.view(1, 1, -1)
        if self.lm.out_norm is not None:
            vector = self.lm.out_norm(vector)
        pull = self.lm.text_linear(vector).reshape(-1).float()
        out = logits.reshape(-1).float()
        self.current = calculate_topk_coherence(pull, out, min(256, out.numel())).item()
        if self.intervene and self.current < self.threshold:
            adjusted = apply_contrastive_penalty(out, pull)
            logits.copy_(adjusted.reshape_as(logits))


def _build(intervene):
    from pathlib import Path
    import torch
    from moshi.models import loaders, LMGen
    from contextlib import ExitStack
    from array import array
    import sys

    # Local paths only. Make third-party loaders fail closed if metadata is absent.
    os.environ["HF_HUB_OFFLINE"] = "1"
    root = Path(os.environ["MOSHI_DIR"])
    names = ("model.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors",
             "tokenizer_spm_32k_3.model")
    weights, mimi_weights, spm = (root / n for n in names)
    if not all(p.is_file() for p in (weights, mimi_weights, spm)):
        raise ValueError(f"Expected local Moshi, Mimi, and SentencePiece files in {root}")
    import sentencepiece
    device = os.environ.get("MOSHI_DEVICE", "cuda")
    mimi = loaders.get_mimi(str(mimi_weights), device=device).eval()
    lm = loaders.get_moshi_lm(str(weights), device=device).eval()
    sp = sentencepiece.SentencePieceProcessor(model_file=str(spm))
    monitor = FrameMonitor(lm, intervene)
    gen = LMGen(lm, use_sampling=False, on_text_logits_hook=monitor.before_sample)
    if int(mimi.sample_rate / mimi.frame_rate) != 1920:
        raise ValueError("Adapter requires original 80 ms Moshi frames")

    class MoshiReplay:
        def __init__(self):
            self.stream = ExitStack()

        def reset(self):
            self.stream.close()
            monitor.current = None
            self.stream.enter_context(mimi.streaming(1))
            self.stream.enter_context(gen.streaming(1))
            self.first = True

        @torch.inference_mode()
        def step(self, frame):
            data = array("h", frame)
            if sys.byteorder != "little":
                data.byteswap()
            audio = torch.tensor(data.tolist(), device=device, dtype=torch.float32).view(1, 1, -1) / 32768
            codes = mimi.encode(audio)
            if self.first:
                gen.step(codes)
                self.first = False
            tokens = gen.step(codes)
            if tokens is None:
                return {"text":"", "output_rms":0.0, "coherence":monitor.current}
            pcm = mimi.decode(tokens[:, 1:])
            token = tokens[0, 0, 0].item()
            piece = sp.id_to_piece(token).replace("▁", " ") if token not in (0, 3, sp.eos_id()) else ""
            return {"text":piece, "output_rms":pcm.float().square().mean().sqrt().item(),
                    "coherence":monitor.current}

    return MoshiReplay()
