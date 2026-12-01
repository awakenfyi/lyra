import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from experiments.reconsideration import text, voice, bridge, make_voice_pair, moshi_adapter, labels
from experiments.reconsideration.compare_voice import compare as compare_voice


def tiny_model():
    torch.manual_seed(123)
    words = ["<unk>", "user", "assistant", "Yes", "No", "Friday", "Thursday", "is", "."]
    raw = Tokenizer(WordLevel({w:i for i,w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>",
        chat_template="{% for m in messages %}{{m.role}} {{m.content}} {% endfor %}assistant ")
    config = LlamaConfig(vocab_size=272, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return LlamaForCausalLM(config).eval(), tok


class PilotTests(unittest.TestCase):
    fixtures = Path(text.__file__).with_name("fixtures.jsonl")

    def test_actual_hf_pipeline(self):
        model, tok = tiny_model()
        pairs = text.read_pairs(self.fixtures, True)
        result = text.compare(pairs, model, tok, 1)
        self.assertEqual(result["heldout_decided_pairs"], 2)
        json.dumps(result, allow_nan=False)
        for p in result["pairs"]:
            self.assertEqual([f["token_id"] for f in p["a"]["frames"]],
                             [f["token_id"] for f in p["b"]["frames"]])
        msg = [{"role":"user","content":"Thursday"}]
        a, x = text.trace(model,tok,msg,"Friday is Thursday",1)
        b, y = text.trace(model,tok,msg,"Thursday is Friday",1)
        self.assertAlmostEqual(a[0]["coherence"], b[0]["coherence"], places=5)
        self.assertTrue(torch.allclose(x,y))
        prefix = text.chat_ids(tok,msg)
        logits = model(torch.tensor([prefix])).logits[0,-1].log_softmax(-1)
        self.assertAlmostEqual(a[0]["surprisal"], -logits[a[0]["token_id"]].item(), places=5)

    def test_gold_gate_and_split(self):
        with self.assertRaises(ValueError):
            bridge.design(self.fixtures)
        with tempfile.TemporaryDirectory() as temp:
            rows = [json.loads(s) for s in self.fixtures.read_text().splitlines()]
            rows[1]["family"] = rows[0]["family"]
            path = Path(temp)/"data"
            path.write_text("\n".join(map(json.dumps,rows)))
            with self.assertRaises(ValueError):
                text.read_pairs(path,True)

    def test_voice_monitor_before_sampling(self):
        ln = torch.nn.LayerNorm(8)
        model = SimpleNamespace(transformer=SimpleNamespace(layers=[ln]),
                                out_norm=torch.nn.LayerNorm(8), text_linear=torch.nn.Linear(8,272))
        monitor = moshi_adapter.FrameMonitor(model, True)
        with torch.no_grad():
            ln(torch.randn(1,1,8))
            logits = torch.zeros(1,1,1,272)
            logits[...,4] = 10
            earlier = logits.clone()
            monitor.before_sample(logits)
            self.assertLess(monitor.current,monitor.threshold)
            self.assertLess(logits[...,4].item(),earlier[...,4].item())
        monitor.hook.remove()

    def test_blind_packets_and_gold_gate(self):
        template = json.loads(self.fixtures.read_text().splitlines()[0])
        source = []
        for i in range(60):
            p = dict(template, id=f"pair-{i}", author="writer", kind="target" if i<50 else "placebo")
            if i >= 50:
                p["edit"] = "small talk"
            for key in ("votes","fixture"):
                del p[key]
            source.append(p)
        reviews = []
        for seed in (2,5):
            sheet, key = labels.packet(source,seed)
            mapping = labels.index(key)
            for row in sheet:
                self.assertNotIn("kind",row)
                m = mapping[row["id"]]
                idx = int(m["original"].split("-")[1])
                row["choice"] = ("first" if m["first"] == "a" else "second") if idx<50 else "equivalent"
            reviews.append((str(seed),sheet,key))
        merged = labels.join(source,reviews)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"gold"
            labels.write(path,merged)
            accepted = bridge.design(path)
            self.assertEqual([r["warranted"] for r in accepted],["a"]*50+["equivalent"]*10)
        with self.assertRaises(ValueError):
            labels.join(source,[reviews[0],reviews[0]])

    def test_agreement_gate_before_loading(self):
        template = json.loads(self.fixtures.read_text().splitlines()[0])
        del template["fixture"]

        def gold(decided, split, placebos=10):
            rows = []
            for i in range(decided + split + placebos):
                kind = "target" if i < decided + split else "placebo"
                second = "b" if decided <= i < decided + split else "a"
                choices = ("a", second) if kind == "target" else ("equivalent", "equivalent")
                votes = [{"rater": r, "warranted": w} for r, w in zip(("r1", "r2"), choices)]
                rows.append(dict(template, id=f"g-{i}", author="writer", kind=kind, blind=True, votes=votes,
                                 edit="frustrated tone" if kind == "placebo" else ""))
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            for name, rows, ok in (("short", gold(41, 9), False), ("room", gold(50, 20), True),
                                   ("unclear", gold(50, 30), False), ("controls", gold(50, 0, 9), False)):
                path = Path(tmp)/name
                path.write_text("\n".join(map(json.dumps, rows)))
                if ok:
                    self.assertEqual(len(bridge.design(path)), 80)
                    for bad in (dict(rows[0], reply_alt=rows[0]["reply"]), dict(rows[-1], reply_alt="Use Ash.")):
                        path.write_text("\n".join(map(json.dumps, [bad if r["id"] == bad["id"] else r for r in rows])))
                        with self.assertRaises(ValueError):
                            bridge.design(path)
                    path.write_text("\n".join(map(json.dumps, [dict(rows[0], reply_alt="Use Ash.")] + rows[1:])))
                    self.assertEqual(len(bridge.design(path)), 80)
                    unnamed = [dict(r, edit="") for r in rows]
                    path.write_text("\n".join(map(json.dumps, unnamed)))
                    with self.assertRaises(ValueError):
                        bridge.design(path)
                else:
                    with self.assertRaises(ValueError):
                        bridge.design(path)

    def test_verdict_rows(self):
        import numpy as np
        rng = np.random.default_rng(7)
        families = [f"f{i % 5}" for i in range(50)]
        lengths = [(-1) ** i * (1 + i % 3) for i in range(50)]
        quiet = (rng.normal(0, 0.002, 12)).tolist()
        down = (-0.05 + rng.normal(0, 0.01, 50)).tolist()
        found = bridge.decide(down, lengths, quiet, families)
        self.assertEqual(found["verdict"], "correlate_found")
        self.assertEqual(set(found["leave_one_family_out"]), set(families))
        self.assertEqual(bridge.decide([-d for d in down], lengths, quiet, families)["verdict"], "null")
        self.assertEqual(bridge.decide(rng.normal(0, 0.01, 50).tolist(), lengths, quiet, families)["verdict"], "null")
        moved = bridge.decide(down, lengths, [-0.03] * 12, families)
        self.assertEqual(moved["verdict"], "not_supported_sensitive_to_irrelevant_edits")
        self.assertTrue(moved["placebo_magnitude_flag"] and moved["placebo_direction_flag"])
        nudged = bridge.decide(down, lengths, [-0.001] * 11 + [0.0], families)
        self.assertFalse(nudged["placebo_magnitude_flag"])
        self.assertTrue(nudged["placebo_direction_flag"])
        self.assertFalse(bridge.placebo_check(down, [-0.001] * 10 + [0.0] * 2)["placebo_direction_flag"])
        tied = [-0.05 * n for n in lengths]
        self.assertEqual(bridge.decide([d + t for d, t in zip(down, tied)], lengths, quiet, families)["verdict"],
                         "positive_withheld_not_separated_from_length")
        self.assertEqual(found["length_check"], "estimated")
        self.assertEqual(bridge.decide(down, [0] * 50, quiet, families)["verdict"], "correlate_found")
        constant = bridge.decide(down, [3] * 50, quiet, families)
        self.assertEqual(constant["length_check"], "not_estimable")
        self.assertEqual(constant["verdict"], "positive_withheld_not_separated_from_length")
        self.assertFalse(bridge.placebo_check(down, [-0.001] * 8 + [0.001] * 2)["placebo_direction_flag"])
        self.assertTrue(bridge.placebo_check(down, [-0.001] * 9 + [0.001])["placebo_direction_flag"])
        early = bridge.before_first_token(down)
        self.assertIn("registered before the reply", early["conclusion"])
        self.assertIn("never sees the reply", early["conclusion"])
        self.assertIn("no reliable indication", bridge.before_first_token([-1] * 17 + [0] * 33)["conclusion"])
        self.assertEqual(bridge.fit_check([])["n"], 0)
        noise = rng.normal(0, 0.002, (50, 4))
        fits = bridge.fit_check((noise + [0.9, 0.8, 0.8, 0.9]).tolist())
        self.assertIn("followed the fit", fits["conclusion"])
        self.assertEqual(fits["follows_fit"], 50)
        reacts = bridge.fit_check((noise + [0.9, 0.8, 0.9, 0.8]).tolist())
        self.assertIn("did not reliably follow", reacts["conclusion"])
        self.assertIn("no reliable indication", bridge.before_first_token([-1, 1] * 25)["conclusion"])
        self.assertIn("no reliable indication", bridge.before_first_token([-d for d in down])["conclusion"])
        carried_by_one = ["f0"] * 30 + [f"f{1 + i % 4}" for i in range(20)]
        lone = [-0.05 + e if f == "f0" else e for f, e in zip(carried_by_one, rng.normal(0, 0.004, 50))]
        fragile = bridge.decide(lone, lengths, quiet, carried_by_one)
        self.assertEqual(fragile["verdict"], "correlate_found_fragile")
        self.assertEqual(fragile["leave_one_family_out"]["f0"], "null")

    def test_stream_replay_and_prefix(self):
        # Artificial PCM markers verify transport and scoring only.
        class Marker:
            def reset(self):
                self.spoke = False

            def step(self, frame):
                result = ""
                if not self.spoke:
                    if frame[:2] == b"\x08\x00":
                        result = " Friday."
                    elif frame[:2] == b"\x09\x00":
                        result = " Thursday."
                self.spoke |= bool(result)
                return {"text":result,"output_rms":0.1 if result else 0.0}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for i in (7,8,9):
                path = root/f"{i}.wav"
                with wave.open(str(path),"wb") as w:
                    w.setparams((1,2,24000,0,"NONE","not compressed"))
                    w.writeframes(bytes([i,0])*1920)
                paths.append(path)
            make_voice_pair.assemble(*paths, root/"pair","Friday","Thursday",80)
            manifest = root/"pair/manifest.json"
            run = voice.run(manifest,Marker(),0)
            delayed = voice.run(manifest,Marker(),160)
            self.assertEqual(run["correct"],2)
            self.assertEqual(delayed["arms"][0]["first_audible_ms"]-run["arms"][0]["first_audible_ms"],160)
            self.assertEqual(compare_voice(run, delayed)["candidate_gains"], 0)
            delayed["arms"][0]["budget_ms"] += 80
            with self.assertRaises(ValueError):
                compare_voice(run,delayed)
            self.assertEqual([r["stimulus_sha256"] for r in run["arms"]],
                             [r["stimulus_sha256"] for r in delayed["arms"]])
            self.assertIsNone(voice.transcript_choice("Not Friday",{"a":["Friday"]}))
            with wave.open(str(root/"pair/b.wav"),"wb") as w:
                w.setparams((1,2,24000,0,"NONE","not compressed"))
                w.writeframes(bytes([1,0])*5760)
            with self.assertRaises(ValueError):
                voice.run(manifest,Marker(),0)


if __name__ == "__main__":
    unittest.main()
