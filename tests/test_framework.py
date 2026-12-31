"""Offline framework checks. No desktop capture or input."""

import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agent_tool as tool
from model import MicroGrounder, encode_text
from train_grounder import PooledGUIDataset, compute_loss, render_synth_desktop


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.app = tool.AgentRuntime(Path("missing.pt"))
        self.frame = Image.new("RGB", (120, 90))
        for target, kwargs in [
            ("agent_tool.grab_screen", {"return_value": (self.frame, {})}),
            ("agent_tool.try_uia_fast_path", {"return_value": None}),
            ("agent_tool.ni._send_inputs", {"side_effect": AssertionError("real input")}),
            ("agent_tool.Path.is_file", {"return_value": False}),
        ]:
            p = patch(target, **kwargs)
            p.start()
            self.addCleanup(p.stop)

    def test_visual_is_optional(self):
        self.assertEqual(self.app.locate("x", mode="visual")["status"], "missing_checkpoint")
        self.assertEqual(self.app.locate("x")["status"], "not_found")
        self.assertIsNone(self.app._engine)

    def test_uia_does_not_require_weights(self):
        hit = {"coord_px": [20, 20], "coord_norm": [167, 222], "confidence": 1.0}
        with patch.object(tool, "try_uia_fast_path", return_value=hit):
            self.assertEqual(self.app.locate("x")["method"], "uia_fast_path")
            self.assertIsNone(self.app._engine)

    def test_request_cannot_enable_input(self):
        with patch.object(tool.ni, "click") as click:
            r = self.app.dispatch({"action": "click_xy", "pid": 1, "x": 1, "y": 1})
            self.assertEqual(r["status"], "blocked")
            click.assert_not_called()

    def test_foreground_guard(self):
        self.app.pid = 123
        with (
            patch.object(tool.win32gui, "GetForegroundWindow", return_value=7),
            patch.object(tool.win32process, "GetWindowThreadProcessId", return_value=(1, 99)),
            patch.object(tool.ni, "hotkey") as hotkey,
        ):
            r = self.app.dispatch({"action": "hotkey", "keys": "ctrl+a"})
            self.assertEqual(r["status"], "blocked")
            hotkey.assert_not_called()

    def test_point_guard(self):
        self.app.pid = 123
        with (
            patch.object(tool.win32gui, "GetForegroundWindow", return_value=7),
            patch.object(tool.win32gui, "WindowFromPoint", return_value=13),
            patch.object(
                tool.win32process,
                "GetWindowThreadProcessId",
                side_effect=lambda hwnd: (1, 123 if hwnd == 7 else 99),
            ),
            patch.object(tool.ni, "click") as click,
        ):
            r = self.app.dispatch({"action": "click_xy", "x": 20, "y": 20})
            self.assertEqual(r["status"], "blocked")
            click.assert_not_called()

    def test_batch_stops_when_target_missing(self):
        r = self.app.dispatch(
            {
                "action": "batch",
                "steps": [{"action": "locate", "target": "x"}, {"action": "status"}],
            }
        )
        self.assertEqual((r["status"], r["steps_run"]), ("not_found", 1))

    def test_screen_diff(self):
        self.assertEqual(tool.image_diff_ratio(self.frame, self.frame), 0)
        self.assertEqual(
            tool.image_diff_ratio(self.frame, Image.new("RGB", self.frame.size, "white")), 1
        )


class BundledModelTests(unittest.TestCase):
    def test_release_contents(self):
        path = tool.DEFAULT_CKPT
        self.assertEqual(
            hashlib.sha256(path.read_bytes()).hexdigest(),
            "b2c235bcba707ea27e0d767cde75f2ca76d6344b286274dcb1f488106599ef96",
        )
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        config = {"img_w": 448, "img_h": 288, "base_c": 64, "text_dim": 256}
        self.assertEqual(set(ckpt), set(config) | {"model_state"})
        self.assertEqual({k: ckpt[k] for k in config}, config)
        self.assertTrue(all(torch.isfinite(t).all() for t in ckpt["model_state"].values()))

    def test_visual_query_offline(self):
        app = tool.AgentRuntime(device="cpu")
        rgb = Image.new("RGB", (448, 288), (48, 48, 48))
        mon = dict(left=0, top=0, width=448, height=288)
        with (
            patch.object(tool, "grab_screen", return_value=(rgb, mon)),
            patch.object(tool, "try_uia_fast_path", side_effect=AssertionError("unexpected UIA")),
        ):
            result = app.locate("设置", mode="visual", conf_thresh=0.0)
        self.assertEqual(result["method"], "micro_grounder")
        self.assertTrue(0 <= result["confidence"] <= 1)
        x, y = result["coord_px"]
        self.assertTrue(0 <= x < 448 and 0 <= y < 288)
        self.assertEqual(sum(p.numel() for p in app.engine.model.parameters()), 3_349_251)


class ModelTests(unittest.TestCase):
    def test_synthetic_batch(self):
        import random

        w, h = 449, 289
        data = PooledGUIDataset(
            [render_synth_desktop(w, h, random.Random(1))], 1, w, h, is_val=True
        )
        batch = {k: v.unsqueeze(0) for k, v in data[0].items()}
        model = MicroGrounder().cpu().eval()
        with torch.no_grad():
            hm, xy, presence = model(batch["img"], batch["text_ids"])
            self.assertEqual(hm.shape, batch["hm"].shape)
            self.assertTrue(torch.isfinite(compute_loss(hm, xy, presence, batch)))
        self.assertEqual(encode_text("TEST"), encode_text("test"))


if __name__ == "__main__":
    unittest.main()
