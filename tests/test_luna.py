"""Luna's test suite. Runs with the standard library:

    python -m unittest discover -s tests -v

(or `pytest` if you have it). Tests that need PyTorch are skipped without it.
"""

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from luna import (GPT, BPETokenizer, CharTokenizer, Config, cross_entropy, generate_ids,
                  load_checkpoint, save_checkpoint)
from luna.checkpoint import read_checkpoint
from luna.generate import generate, sampling_distribution
from luna.optim import AdamW, clip_grad_norm, lr_at
from luna.tokenizer import merge_pair

TINY = Config(vocab_size=11, block_size=8, n_embd=12, n_head=3, n_layer=2, dropout=0.0)

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def reference_merge(ids, a, b, new):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class TestGradients(unittest.TestCase):
    """The hand-written backward passes must agree with finite differences."""

    def test_every_parameter_matches_numerical_gradient(self):
        model = GPT(TINY, seed=0, dtype=np.float64)
        rng = np.random.default_rng(1)
        x = rng.integers(0, TINY.vocab_size, size=(2, TINY.block_size))
        y = rng.integers(0, TINY.vocab_size, size=(2, TINY.block_size))
        # make the biases and norms non-trivial so their gradients are tested too
        for name, p in model.named_parameters().items():
            if p.data.ndim == 1:
                p.data = p.data + rng.standard_normal(p.data.shape) * 0.1

        _, dlogits = cross_entropy(model.forward(x), y)
        model.backward(dlogits)

        eps = 1e-5
        for name, p in model.named_parameters().items():
            analytic = p.grad.copy()
            flat = p.data.reshape(-1)
            for j in rng.choice(flat.size, size=min(6, flat.size), replace=False):
                old = flat[j]
                flat[j] = old + eps
                up = cross_entropy(model.forward(x), y)[0]
                flat[j] = old - eps
                down = cross_entropy(model.forward(x), y)[0]
                flat[j] = old
                numeric = (up - down) / (2 * eps)
                self.assertAlmostEqual(analytic.reshape(-1)[j], numeric, delta=1e-6 + 1e-4 * abs(numeric),
                                       msg=f"gradient of {name}[{j}]")

    def test_cross_entropy_of_uniform_logits_is_log_vocab(self):
        logits = np.zeros((2, 3, 7))
        loss, grad = cross_entropy(logits, np.zeros((2, 3), dtype=int))
        self.assertAlmostEqual(loss, np.log(7))
        self.assertAlmostEqual(float(grad.sum()), 0.0, places=12)

    def test_dropout_is_off_in_eval_mode(self):
        model = GPT(TINY.replace(dropout=0.5), seed=0)
        x = np.zeros((1, 4), dtype=int)
        np.testing.assert_array_equal(model.eval().forward(x), model.forward(x))


class TestKVCache(unittest.TestCase):
    def test_incremental_steps_match_full_forward(self):
        model = GPT(TINY, seed=3).eval()
        ids = np.random.default_rng(0).integers(0, TINY.vocab_size, size=TINY.block_size)
        full = model.forward(ids[None])[0]
        cache = model.new_cache()
        np.testing.assert_allclose(model.step(ids[:3], cache), full[2], atol=1e-5)
        for t in range(3, len(ids)):
            np.testing.assert_allclose(model.step(ids[t:t + 1], cache), full[t], atol=1e-5)

    def test_context_overflow_is_rejected(self):
        model = GPT(TINY, seed=0)
        with self.assertRaises(ValueError):
            model.step(np.zeros(TINY.block_size + 1, dtype=int), model.new_cache())
        with self.assertRaises(ValueError):
            model.forward(np.zeros((1, TINY.block_size + 1), dtype=int))


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.model = GPT(TINY, seed=5).eval()

    def test_seed_makes_output_reproducible(self):
        a = generate_ids(self.model, [1, 2], 30, seed=42)
        b = generate_ids(self.model, [1, 2], 30, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 32)

    def test_greedy_matches_argmax_of_full_forward(self):
        out = generate_ids(self.model, [4, 2, 7], 4 * TINY.block_size, temperature=0)
        # the slide-and-rebuild window must not change what greedy decoding picks
        # while the context still fits, and must keep going after it doesn't
        self.assertEqual(len(out), 3 + 4 * TINY.block_size)
        for t in range(3, TINY.block_size):
            logits = self.model.forward(np.array([out[:t]]))[0, -1]
            self.assertEqual(out[t], int(logits.argmax()))

    def test_details_report_probabilities_and_attention(self):
        steps = list(generate(self.model, [1, 2, 3], 3, seed=0, details=True, top_n=4, attention_n=2))
        for i, s in enumerate(steps):
            self.assertEqual(len(s.top), 4)
            self.assertTrue(all(0 <= pos < 3 + i for pos, _ in s.attention))
            self.assertGreater(s.prob, 0)

    def test_sampling_distribution(self):
        logits = np.array([1.0, 3.0, 2.0, 0.0])
        np.testing.assert_array_equal(sampling_distribution(logits, temperature=0), [0, 1, 0, 0])
        top2 = sampling_distribution(logits, 1.0, top_k=2)
        self.assertEqual(set(np.flatnonzero(top2)), {1, 2})
        nucleus = sampling_distribution(logits, 1.0, top_p=0.5)
        np.testing.assert_array_equal(np.flatnonzero(nucleus), [1])
        self.assertAlmostEqual(float(sampling_distribution(logits, 2.0).sum()), 1.0)


class TestTokenizers(unittest.TestCase):
    def test_char_round_trip_and_unknown_characters(self):
        tok = CharTokenizer()
        self.assertEqual(tok.vocab_size, 65)
        self.assertEqual(tok.decode(tok.encode("To be, or not to be?")), "To be, or not to be?")
        self.assertEqual(tok.decode(tok.encode("café #1")), "caf ")  # é, # and 1 never appear
        self.assertEqual(tok.unknown("café #1"), ["#", "1", "é"])
        with self.assertRaises(ValueError):
            tok.encode("#", errors="strict")

    def test_default_vocabulary_is_tiny_shakespeare(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "input.txt")
        if not os.path.exists(path):
            self.skipTest("input.txt not present")
        with open(path, encoding="utf-8") as f:
            self.assertEqual(CharTokenizer.from_text(f.read()).chars, CharTokenizer().chars)

    def test_vectorised_merge_matches_reference(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            ids = rng.integers(0, 3, size=rng.integers(0, 25)).astype(np.int32)
            a, b = (int(v) for v in rng.integers(0, 3, size=2))
            self.assertEqual(merge_pair(ids, a, b, 9).tolist(), reference_merge(ids.tolist(), a, b, 9))

    def test_bpe_round_trip_and_consistency_with_training(self):
        text = "the cat sat on the mat. the cat ate the rat. " * 20
        tok = BPETokenizer.train(text, 40)
        self.assertGreater(tok.vocab_size, len(set(text)))
        ids = tok.encode(text)
        self.assertLess(len(ids), len(text) / 2)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(tok.decode(tok.encode("a cat on a hat!")), "a cat on a hat")  # '!' never seen
        restored = BPETokenizer(tok.chars, tok.merges)
        self.assertEqual(restored.encode(text), ids)


class TestCheckpoints(unittest.TestCase):
    def test_round_trip_keeps_weights_config_and_tokenizer(self):
        tok = BPETokenizer.train("abracadabra " * 30, 20)
        config = TINY.replace(vocab_size=tok.vocab_size)
        model = GPT(config, seed=1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.npz")
            save_checkpoint(path, model.state_dict(), config, tok, {"step": 7})
            loaded, tok2 = load_checkpoint(path)
            _, _, _, meta = read_checkpoint(path)
        self.assertEqual(loaded.config, config)
        self.assertEqual(tok2.merges, tok.merges)
        self.assertEqual(meta["step"], 7)
        ids = np.array([[1, 2, 3]])
        np.testing.assert_array_equal(loaded.forward(ids), model.eval().forward(ids))

    def test_reads_the_original_per_head_format(self):
        config = Config(vocab_size=65, block_size=256, n_embd=24, n_head=3, n_layer=2)
        model = GPT(config, seed=2)
        legacy = {}
        for name, value in model.state_dict().items():
            block, _, kind = name.rpartition("_")
            if kind in ("wq", "wk", "wv"):
                hs = config.n_embd // config.n_head
                for j in range(config.n_head):
                    legacy[f"{block}_h{j}_{kind}"] = value[:, j * hs:(j + 1) * hs]
            else:
                legacy[name] = value
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.npz")
            np.savez(path, **legacy)
            loaded, tok = load_checkpoint(path)
        self.assertEqual((loaded.config.n_head, loaded.config.n_layer), (3, 2))
        self.assertEqual(tok.vocab_size, 65)
        ids = np.array([[5, 6, 7]])
        np.testing.assert_allclose(loaded.forward(ids), model.eval().forward(ids), atol=1e-6)

    def test_missing_file_explains_how_to_get_weights(self):
        with self.assertRaisesRegex(FileNotFoundError, "train"):
            load_checkpoint("definitely-not-here.npz")


class TestTraining(unittest.TestCase):
    def test_optimizer_learns_a_repeating_sequence(self):
        config = TINY.replace(vocab_size=5)
        model = GPT(config, seed=0).train()
        params = model.named_parameters()
        opt = AdamW(params, lr=1e-2)
        seq = np.array([[0, 1, 2, 3, 4, 0, 1, 2, 3]])
        first = None
        for _ in range(60):
            loss, d = cross_entropy(model.forward(seq[:, :-1]), seq[:, 1:])
            first = first if first is not None else loss
            model.backward(d)
            clip_grad_norm(params, 1.0)
            opt.step()
        self.assertLess(loss, first / 5)

    def test_lr_schedule(self):
        self.assertAlmostEqual(lr_at(0, 100, 1.0, warmup=10), 0.1)
        self.assertAlmostEqual(lr_at(9, 100, 1.0, warmup=10), 1.0)
        self.assertAlmostEqual(lr_at(100, 100, 1.0, warmup=10, min_ratio=0.1), 0.1)

    def test_train_writes_a_usable_checkpoint(self):
        from luna.train import train
        text = "to be or not to be, that is the question. " * 60
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "data.txt")
            with open(data, "w", encoding="utf-8") as f:
                f.write(text)
            out, val = train(data_path=data, out=os.path.join(d, "t.npz"), config=TINY, steps=40,
                             batch_size=8, lr=3e-3, eval_interval=20, eval_batches=2,
                             sample_tokens=0, log=lambda *_: None)
            model, tok = load_checkpoint(out)
        self.assertLess(val, np.log(tok.vocab_size))
        self.assertEqual(model.config.vocab_size, len(set(text)))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestTorchBackend(unittest.TestCase):
    def test_torch_model_matches_numpy_model(self):
        import torch
        from luna.torch_backend import TorchGPT
        model = GPT(TINY, seed=4).eval()
        twin = TorchGPT(TINY).eval()
        twin.load_numpy_state(model.state_dict())
        ids = np.random.default_rng(0).integers(0, TINY.vocab_size, size=(2, TINY.block_size))
        with torch.no_grad():
            theirs = twin(torch.from_numpy(ids).long()).numpy()
        np.testing.assert_allclose(theirs, model.forward(ids), atol=1e-5)
        for name, value in twin.numpy_state().items():
            np.testing.assert_array_equal(value, model.state_dict()[name])


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from luna.server import make_server
        cls.server = make_server(GPT(TINY.replace(vocab_size=65), seed=0).eval(), CharTokenizer(), port=0)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post(self, body, route="/api/generate"):
        req = urllib.request.Request(self.url + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30)

    def test_page_and_info(self):
        with urllib.request.urlopen(self.url + "/", timeout=10) as r:
            self.assertIn(b"Luna", r.read())
        with urllib.request.urlopen(self.url + "/api/info", timeout=10) as r:
            info = json.load(r)
        self.assertEqual(info["config"]["n_layer"], 2)
        self.assertEqual(len(info["vocab"]), 65)

    def test_generate_streams_tokens(self):
        with self.post({"prompt": "Hié", "max_tokens": 12, "seed": 1, "temperature": 0.5}) as r:
            events = [json.loads(line[6:]) for line in r.read().decode().split("\n\n") if line]
        self.assertEqual(events[0]["prompt"], ["H", "i"])
        self.assertEqual(events[0]["dropped"], ["é"])
        self.assertTrue(events[-1]["done"])
        self.assertEqual(len(events) - 2, 12)
        self.assertTrue(all("top" in e and "attn" in e for e in events[1:-1]))

    def test_bad_requests_get_400(self):
        for body in ({"prompt": 5}, {"temperature": "hot"}, ["not", "an", "object"]):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post(body)
            self.assertEqual(ctx.exception.code, 400)
        for body in ({"history": []}, {"history": [["A", 1]]}, {"history": [["A", "hi"]], "luna": "a\nb"}):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.post(body, "/api/chat")
            self.assertEqual(ctx.exception.code, 400)

    def test_chat_reply_stops_at_end_of_speech(self):
        body = {"history": [["ROMEO", "Hello there."]], "user": "ROMEO", "luna": "JULIET",
                "max_tokens": 400, "seed": 0}
        with self.post(body, "/api/chat") as r:
            events = [json.loads(line[6:]) for line in r.read().decode().split("\n\n") if line]
        self.assertEqual("".join(events[0]["prompt"]), "ROMEO:\nHello there.\n\nJULIET:\n")
        text = "".join(e["t"] for e in events[1:-1])
        # either the speech ended with a blank line or it ran out of tokens
        self.assertTrue(text.endswith("\n\n") or len(events) - 2 == 400)
        self.assertNotIn("\n\n", text[:-2])


class TestDialogue(unittest.TestCase):
    def test_prompt_is_a_play_script(self):
        from luna.generate import dialogue_prompt
        script = dialogue_prompt([("ROMEO", " Hi. "), ("JULIET", "Ho.")], "ROMEO", "JULIET")
        self.assertEqual(script, "ROMEO:\nHi.\n\nJULIET:\nHo.\n\nJULIET:\n")

    def test_until_stops_after_the_stop_string(self):
        from luna.generate import Step, until
        tok = CharTokenizer()
        steps = [Step(t) for t in tok.encode("ab\n\ncd")]
        got = "".join(text for _, text in until(iter(steps), tok, ["\n\n"]))
        self.assertEqual(got, "ab\n\n")


if __name__ == "__main__":
    unittest.main()
