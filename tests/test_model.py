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
        h = torch.randn(2, 13, 64)
        w = torch.randn(2, 16, 16)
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
        torch.testing.assert_close(actual, block.mem_out(torch.stack(expected, 1)))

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

    def test_chat(self):
        model = PHONONOmega196M(**CONFIGS["tiny"]).eval()
        text, states = settle_reply_wave(model, prompt("hi", "cpu"), None, 16, 3, 0, 2)
        self.assertIsInstance(text, str)
        self.assertEqual(len(states), 2)
        self.assertEqual(states[0].dtype, torch.float32)
