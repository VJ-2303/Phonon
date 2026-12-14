import unittest
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch unavailable")

import torch
from torch.nn.functional import normalize
from phonon.config import CONFIGS
from phonon.model import MorphodynamicChimeraBlock, PHONONOmega196M, denoise
from phonon.optimizer import HybridTurboMuonAdamW
from phonon.decoding import prompt, settle_reply_wave


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)

    def test_parameters(self):
        with torch.device("meta"):
            model = PHONONOmega196M()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 195861040)

    def test_delta_recurrence(self):
        block = MorphodynamicChimeraBlock(64, d_mem=16, chunk_size=5)
        h = torch.randn(2, 13, 64, requires_grad=True)
        initial = w = torch.randn(2, 16, 16, requires_grad=True)
        actual, final = block.apical_basal_memory(h, w)
        keys, values, queries = block.kvq_proj(h).chunk(3, -1)
        gates = block.gate_proj(h).sigmoid()
        expected = []
        for i in range(h.size(1)):
            k = normalize(keys[:, i], dim=-1).unsqueeze(-1)
            q = normalize(queries[:, i], dim=-1).unsqueeze(-1)
            error = values[:, i, :, None] - w @ k
            alpha = (0.05 * gates[:, i, 0, None, None]).clamp_min(0.002)
            eta = 0.30 * gates[:, i, 1, None, None]
            w = (1 - alpha) * w + eta * error @ k.mT
            expected.append((w @ q).squeeze(-1))
        torch.testing.assert_close(final, w)
        self.assert_value_and_gradients(
            torch.cat((actual, final.reshape(2, 4, 64)), 1),
            torch.cat((block.mem_out(torch.stack(expected, 1)), w.reshape(2, 4, 64)), 1),
            (h, initial, block.kvq_proj.weight, block.gate_proj.weight),
        )

    def test_rotary_chunk_invariance(self):
        block = MorphodynamicChimeraBlock(64, d_mem=16, chunk_size=1)
        h = torch.randn(2, 17, 64)
        expected = block.complex_rotary_mimo(h)
        block.chunk_size = 8
        torch.testing.assert_close(block.complex_rotary_mimo(h), expected)

    def test_backward_checkpoint_and_step(self):
        model = PHONONOmega196M(**CONFIGS["tiny"])
        opt = HybridTurboMuonAdamW(model)
        x = torch.randint(1, 256, (2, 48))
        for mode in ("none", "half", "full"):
            opt.zero_grad()
            loss, *_ = denoise(model, x[:, :32], x[:, 32:], mode, noise=torch.ones(2))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            opt.step()
            opt.load_state_dict(opt.state_dict())

    def test_muon(self):
        layer = torch.nn.Linear(128, 256)
        opt = HybridTurboMuonAdamW(layer)
        old = layer.weight.detach().clone()
        layer(torch.randn(3, 128)).square().mean().backward()
        opt.step()
        self.assertTrue(torch.isfinite(layer.weight).all())
        self.assertFalse(torch.equal(old, layer.weight))

    def test_muon_exclusions_and_group_clipping(self):
        with torch.device("meta"):
            full = PHONONOmega196M()
        opt_full = HybridTurboMuonAdamW(full)
        self.assertEqual(len(opt_full.adam.param_groups), 2)
        self.assertAlmostEqual(
            opt_full.adam.param_groups[1]["base_lr"],
            opt_full.base_lr_adam / (4 * (24 ** 0.5)),
        )
        muon_ids = {id(p) for ps in opt_full.shape_buckets.values() for p in ps}
        self.assertNotIn(id(full.patch_in.weight), muon_ids)
        self.assertNotIn(id(full.patch_out.weight), muon_ids)
        self.assertNotIn(id(full.blocks[0].mimo_out.weight), muon_ids)

        model = PHONONOmega196M(**dict(CONFIGS["tiny"], n_layers=4))
        opt = HybridTurboMuonAdamW(model)
        opt.set_lr_scale(0.5)
        self.assertAlmostEqual(opt.adam.param_groups[0]["lr"], 3e-4)
        self.assertAlmostEqual(opt.adam.param_groups[1]["lr"], 3e-4 / (4 * (8 ** 0.5)))
        model.byte_emb.weight.grad = torch.full_like(model.byte_emb.weight, 1e-3)
        model.blocks[0].mimo_out.weight.grad = torch.full_like(model.blocks[0].mimo_out.weight, 100.0)
        total = opt.clip_gradients(1.0)
        self.assertGreater(total.item(), 100.0)
        # Main AdamW parameters keep their uncrushed gradient when mimo_out spikes.
        self.assertAlmostEqual(model.byte_emb.weight.grad.norm().item(), (256 * 64 // 4) ** 0.5 * 1e-3, places=5)

    def test_chat(self):
        model = PHONONOmega196M(**CONFIGS["tiny"]).eval()
        text, states = settle_reply_wave(model, prompt("hi", "cpu"), None, 16, 3, 0, 2)
        self.assertIsInstance(text, str)
        self.assertEqual(len(states), 2)
        self.assertEqual(states[0].dtype, torch.float32)

    def test_rotary_against_sequential_trapezoid(self):
        # Two groups and a partial final chunk. Rotate the state directly
        # instead of accumulating phases on the keys and queries.
        block = MorphodynamicChimeraBlock(512, d_mem=16, chunk_size=4)
        h = torch.randn(1, 9, 512, requires_grad=True)
        rot, damp = block.rot_damp_proj(h).chunk(2, -1)
        angle = rot.reshape(1, 9, 2, 4, 32).mean(3) / 2
        decay = (3 - damp.reshape(1, 9, 2, 128).mean(-1)).sigmoid()
        k, q = [z.reshape(1, 9, 2, 4, 64) for z in block.mimo_in(h).chunk(2, -1)]
        v = h.reshape_as(k)
        state = h.new_zeros(1, 2, 64, 64)
        previous = torch.zeros_like(state)
        outputs = []
        for i in range(9):
            a = angle[:, i, :, :, None]
            even, odd = (state + previous / 2).reshape(1, 2, 32, 2, 64).unbind(3)
            rotated = torch.stack((even * a.cos() - odd * a.sin(),
                                   even * a.sin() + odd * a.cos()), 3).flatten(2, 3)
            previous = k[:, i].mT @ v[:, i] / 8
            state = decay[:, i, :, None, None] * rotated + previous / 2
            outputs.append(q[:, i] @ state)
        y = torch.stack(outputs, 1).reshape_as(h)
        expected = block.mimo_out(torch.cat((torch.nn.functional.silu(y), y), -1))
        self.assert_value_and_gradients(block.complex_rotary_mimo(h), expected,
                                        (h, block.rot_damp_proj.weight, block.mimo_in.weight))

    def assert_value_and_gradients(self, actual, expected, inputs):
        torch.testing.assert_close(actual, expected)
        probe = torch.randn_like(actual)
        got = torch.autograd.grad(actual, inputs, probe)
        reference = torch.autograd.grad(expected, inputs, probe)
        torch.testing.assert_close(got, reference, atol=2e-5, rtol=2e-4)

    def test_checkpoint_gradient_parity(self):
        model = PHONONOmega196M(**CONFIGS["tiny"])
        x = torch.randint(4, 256, (2, 52))
        for mode in ("none", "half", "full"):
            loss = denoise(model, x[:, :36], x[:, 36:], mode, torch.ones(2))[0]
            grads = torch.autograd.grad(loss, tuple(model.parameters()))
            if mode == "none":
                reference = grads
            else:
                torch.testing.assert_close(grads, reference, atol=0, rtol=0)

    def test_masked_loss_excludes_target_padding(self):
        model = PHONONOmega196M(**CONFIGS["tiny"])
        ctx = torch.randint(4, 256, (2, 16))
        tgt = torch.tensor([[65, 10, 0, 0], [66, 67, 68, 3]])
        loss, _, _, nll, count, term = denoise(model, ctx, tgt, "none", torch.ones(2))
        logits = model(torch.cat((ctx, torch.zeros_like(tgt)), 1), ckpt_mode="none")[0]
        logp = logits[:, -4:].log_softmax(-1)
        first = -logp[0, range(2), tgt[0, :2]].sum()
        second = -logp[1, range(4), tgt[1]].sum()
        self.assertEqual(count.item(), 6)
        torch.testing.assert_close(nll, first + second)
        torch.testing.assert_close(loss, (first / 2 + second / 4) / 2)
        torch.testing.assert_close(term, loss.detach())

    def test_padding_preserves_carried_memory(self):
        model = PHONONOmega196M(**CONFIGS["tiny"]).eval()
        x = torch.randint(4, 256, (2, 52))
        states = [torch.randn(2, 16, 16) for _ in model.blocks]
        a, wa, _ = model(x, states)
        b, wb, _ = model(torch.nn.functional.pad(x, (12, 0), value=1), states)
        torch.testing.assert_close(a, b[:, 12:])
        torch.testing.assert_close(wa, wb)

    def test_deep_rotary_initialization_and_reload(self):
        config = dict(CONFIGS["tiny"], n_layers=12)
        model = PHONONOmega196M(**config)
        for block in model.blocks:
            self.assertLess(block.mimo_out.weight.abs().max().item(), 0.005)
        with torch.no_grad():
            model.blocks[0].mimo_out.weight.fill_(0.25)
        restored = PHONONOmega196M(**config)
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.blocks[0].mimo_out.weight,
                                   model.blocks[0].mimo_out.weight)

    def test_bfloat_norm_keeps_master_gradient(self):
        norm = PHONONOmega196M(**CONFIGS["tiny"]).norm_f
        x = torch.randn(2, 8, 64).bfloat16()
        y = norm(x)
        torch.testing.assert_close(y.float(), norm(x.float()), atol=0.02, rtol=0.01)
        y.sum().backward()
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(norm.weight.grad.dtype, torch.float32)

    def test_deep_input_gradient_amplification(self):
        torch.manual_seed(42)
        model = PHONONOmega196M(**dict(CONFIGS["tiny"], n_layers=12))
        x = torch.randint(4, 256, (4, 96))

        def input_grad():
            loss = denoise(model, x[:, :64], x[:, 64:], "none", torch.ones(4))[0]
            return torch.autograd.grad(loss, model.patch_in.weight)[0].norm().item()

        scaled = input_grad()
        with torch.no_grad():
            for block in model.blocks:
                block.mimo_out.weight.mul_(block.rank * (2 * len(model.blocks)) ** 0.5)
        self.assertGreater(scaled, 0)
        self.assertLess(scaled, input_grad() / 10)

    def test_mask_importance(self):
        from phonon.model import training_mask
        valid = torch.tensor([[True, True, False]]).expand(50000, -1)
        mask, weights = training_mask(valid, torch.full((50000,), 0.25))
        self.assertTrue(mask.any(1).all())
        self.assertFalse(mask[:, 2].any())
        for i in range(2):
            self.assertAlmostEqual((weights * mask[:, i]).mean().item(), 0.25, delta=0.006)
        self.assertAlmostEqual(weights.mean().item(), 1-0.75**2, delta=0.006)

    def test_short_reply_training_only(self):
        model = PHONONOmega196M(**CONFIGS["tiny"])
        ctx = torch.tensor([[65, 66, 67, 68]])
        tgt = torch.tensor([[79, 75, 3, 0]])
        noise = torch.tensor([0.1])
        loss, _, _, _, count, _ = denoise(model, ctx, tgt, "none", noise)
        loss.backward()
        self.assertEqual(count.item(), 3)
        self.assertGreater(model.patch_out.weight.grad.norm().item(), 0)
        model.eval()
        torch.manual_seed(0)
        self.assertEqual(denoise(model, ctx, tgt, "none", noise)[4].item(), 0)

    def test_per_layer_norms(self):
        from phonon.optimizer import layer_gradient_norms
        model = PHONONOmega196M(**CONFIGS["tiny"])
        model(torch.randint(4, 256, (2, 40)))[0].sum().backward()
        norms = layer_gradient_norms(model)
        for norm, block in zip(norms, model.blocks):
            ref = torch.cat([p.grad.flatten() for p in block.parameters()]).norm()
            torch.testing.assert_close(norm, ref)

    def test_radial_dynamics(self):
        block = MorphodynamicChimeraBlock(64, amplitude=True)
        x = normalize(torch.randn(1, 3, 8, 8), dim=-1)
        r = torch.tensor([0.5, 1., 2.]).view(1, 3, 1, 1)
        y, _ = block.chimera_step(x, torch.zeros(1, 3, 64), radius=r)
        radii = y.norm(dim=-1)
        self.assertTrue(((radii[:, 0] > .5) & (radii[:, 0] < 1)).all())
        torch.testing.assert_close(radii[:, 1], torch.ones_like(radii[:, 1]))
        self.assertTrue(((radii[:, 2] > 1) & (radii[:, 2] < 2)).all())
        radii.sum().backward()
        self.assertGreater(block.cgl_gamma.grad.norm().item(), 1e-4)

    def test_streaming_state_gradient_and_reset(self):
        from memory_experiment import carry, conversation, QUERY, batch
        model = PHONONOmega196M(**CONFIGS["tiny"])
        rows = list(conversation(3, False, 100))
        states = carry(model, rows)
        query = batch([QUERY] * 4)
        scores = model(query, W_states=states, ckpt_mode="none")[0]
        grads = torch.autograd.grad(scores.square().mean(), states)
        self.assertTrue(all(g.norm() > 0 and g.isfinite().all() for g in grads))
        reset = model(query, ckpt_mode="none")[0]
        torch.testing.assert_close(reset[0], reset[1])
        self.assertFalse(torch.allclose(scores[0], scores[1]))

    def test_utf8_waves(self):
        from phonon.decoding import constrain_utf8
        import random
        rng = random.Random(42)
        for raw in ["abc🌊東京".encode(), b"\xed\xa0\x80\xf4\xbf\x80\x80", b"abc\xf0",
                    *(rng.randbytes(32) for _ in range(500))]:
            answer = bytearray()
            pending = ()
            for i in range(0, len(raw), 4):
                wave, pending = constrain_utf8(raw[i:i+4], len(raw)-i, pending)
                answer.extend(wave)
                if wave[-1] in (3, 10):
                    break
            self.assertFalse(pending)
            answer.decode("utf8")
            if raw.startswith(b"abc") and len(raw) > 4:
                self.assertEqual(answer, raw)

    def test_early_commit(self):
        class Stub:
            patch_size = 4

            def __init__(self):
                self.calls = 0

            def __call__(self, seq, **kwargs):
                self.calls += 1
                scores = torch.zeros(1, 32, 256)
                scores[0, range(4), [79, 75, 10, 32]] = 50
                return scores, seq, None

        slow, fast = Stub(), Stub()
        args = (prompt("test", "cpu"), None, 32, 8, 0)
        original, state = settle_reply_wave(slow, *args)
        early, other = settle_reply_wave(fast, *args, utf8=True, early_exit=True)
        self.assertEqual(original, "OK")
        self.assertEqual(early, original)
        torch.testing.assert_close(state, other)
        self.assertLess(fast.calls, slow.calls)

    def test_switch_to_long_preserves_state(self):
        from unittest.mock import patch
        model = PHONONOmega196M(**CONFIGS["tiny"])
        opt = HybridTurboMuonAdamW(model)
        x = torch.randint(4, 256, (2, 64))
        original = set(model.state_dict())
        with patch("torch.compile", side_effect=lambda f, **kw: f):
            model.set_compilation(True)
            opt.set_compilation(True)
            self.assertEqual(original, set(model.state_dict()))
            model(x)[0].square().mean().backward()
            opt.step()
            expected = model(x)[0]
        model.set_compilation(False)
        opt.set_compilation(False)
        self.assertIsNone(model._compiled_blocks)
        self.assertEqual(original, set(model.state_dict()))
        torch.testing.assert_close(model(x)[0], expected, rtol=0, atol=0)
