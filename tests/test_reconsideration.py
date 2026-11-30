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
