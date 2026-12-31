"""Local GUI Grounding executor (Hybrid UIA Fast-Path + MicroGrounder VLM fallback).

Supports single-shot CLI or persistent stdin/stdout JSON Lines interface for local callers.
"""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import mss
import numpy as np
import torch
import uiautomation as auto
from model import MicroGrounder, encode_text
from PIL import Image

DEFAULT_CKPT = Path(__file__).resolve().parents[1] / "weights" / "micro_grounder_v3.pt"


def grab_screen(monitor_idx: int = 1) -> tuple[Image.Image, dict[str, int]]:
    with mss.MSS() as sct:
        mon = sct.monitors[min(monitor_idx, len(sct.monitors) - 1)]
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    return img, mon


def try_uia_fast_path(
    target: str, mon: dict[str, int], max_depth: int = 7, timeout_s: float = 0.25
) -> dict[str, Any] | None:
    """Fast path: match target text directly in Windows UI Automation tree."""
    needle = target.strip().lower()
    for prefix in ("点击", "点开", "打开", "选中", "click "):
        if needle.startswith(prefix):
            needle = needle[len(prefix) :].strip()
    for suffix in ("按钮", "图标", "标签", "菜单", " button", " tab"):
        if needle.endswith(suffix):
            needle = needle[: -len(suffix)].strip()
    if not needle:
        return None

    mx, my, mw, mh = mon["left"], mon["top"], mon["width"], mon["height"]
    t0 = time.perf_counter()
    best = None
    best_score = 0

    root = auto.GetRootControl()
    stack = [(root, 0)]
    while stack and (time.perf_counter() - t0) < timeout_s:
        ctrl, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            name = (ctrl.Name or "").strip().lower()
            rect = ctrl.BoundingRectangle
            if name and rect is not None and not ctrl.IsOffscreen:
                score = 0
                if name == needle:
                    score = 100
                elif needle in name:
                    score = 60 - min(40, len(name) - len(needle))
                if (
                    score > best_score
                    and rect.right > mx
                    and rect.bottom > my
                    and rect.left < mx + mw
                    and rect.top < my + mh
                ):
                    cx = (max(mx, rect.left) + min(mx + mw, rect.right)) // 2
                    cy = (max(my, rect.top) + min(my + mh, rect.bottom)) // 2
                    best_score = score
                    best = {
                        "name": ctrl.Name,
                        "coord_px": [int(cx), int(cy)],
                        "coord_norm": [round((cx - mx) / mw * 1000), round((cy - my) / mh * 1000)],
                        "confidence": round(score / 100.0, 3),
                    }
                    if score == 100:
                        return best
            if depth < max_depth:
                for ch in reversed(ctrl.GetChildren()[:60]):
                    stack.append((ch, depth + 1))
        except Exception:
            continue
    return best


class LocalGrounderEngine:
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.img_w = int(ckpt.get("img_w", 448))
        self.img_h = int(ckpt.get("img_h", 288))
        base_c = int(ckpt.get("base_c", 64))
        text_dim = int(ckpt.get("text_dim", 256))
        self.model = MicroGrounder(text_dim=text_dim, base_c=base_c).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        # Warmup
        dummy_img = torch.zeros(1, 3, self.img_h, self.img_w, device=self.device)
        dummy_t = torch.zeros(1, 32, dtype=torch.long, device=self.device)
        with torch.no_grad():
            self.model(dummy_img, dummy_t)

    @torch.no_grad()
    def predict_visual(
        self, img: Image.Image, target: str, mon: dict[str, int], conf_thresh: float = 0.5
    ) -> dict[str, Any]:
        resized = img.resize((self.img_w, self.img_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        text_t = torch.tensor([encode_text(target)], dtype=torch.long, device=self.device)

        with torch.amp.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=(self.device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            hm_logits, _, pres_logit = self.model(img_t, text_t)

        prob_present = float(torch.sigmoid(pres_logit[0]).item())
        _B, _, H, W = hm_logits.shape
        hm_2d = hm_logits[0, 0].float()
        idx = int(hm_2d.view(-1).argmax().item())
        py_i, px_i = idx // W, idx % W
        # Sub-pixel 3x3 softmax local centroid refinement
        y0, y1 = max(0, py_i - 1), min(H, py_i + 2)
        x0, x1 = max(0, px_i - 1), min(W, px_i + 2)
        patch = hm_2d[y0:y1, x0:x1]
        weights = torch.softmax(patch.reshape(-1), dim=-1).view(patch.shape)
        ys = torch.arange(y0, y1, device=hm_2d.device, dtype=torch.float32).view(-1, 1)
        xs = torch.arange(x0, x1, device=hm_2d.device, dtype=torch.float32).view(1, -1)
        nx = float(((weights * xs).sum().item() + 0.5) / W)
        ny = float(((weights * ys).sum().item() + 0.5) / H)
        px = int(mon["left"] + nx * mon["width"])
        py = int(mon["top"] + ny * mon["height"])

        if prob_present < conf_thresh:
            return {
                "status": "not_found",
                "method": "micro_grounder",
                "coord_px": None,
                "coord_norm": None,
                "confidence": round(prob_present, 3),
            }
        return {
            "status": "ok",
            "method": "micro_grounder",
            "coord_px": [px, py],
            "coord_norm": [round(nx * 1000), round(ny * 1000)],
            "confidence": round(prob_present, 3),
        }

    def execute_query(
        self, target: str, use_uia: bool = True, monitor_idx: int = 1, return_crop: bool = False
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        img, mon = grab_screen(monitor_idx)

        result = None
        if use_uia:
            hit = try_uia_fast_path(target, mon)
            if hit:
                result = {"status": "ok", "method": "uia_fast_path", **hit}

        if result is None:
            result = self.predict_visual(img, target, mon)

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if return_crop and result.get("coord_norm"):
            nx, ny = result["coord_norm"]
            cx = int(nx / 1000.0 * img.width)
            cy = int(ny / 1000.0 * img.height)
            box = (
                max(0, cx - 160),
                max(0, cy - 100),
                min(img.width, cx + 160),
                min(img.height, cy + 100),
            )
            buf = io.BytesIO()
            img.crop(box).save(buf, format="JPEG", quality=80)
            result["crop_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--target", type=str, default="")
    parser.add_argument("--no-uia", action="store_true")
    parser.add_argument("--server", action="store_true", help="Run JSON-lines stdin/stdout loop")
    args = parser.parse_args()

    if not Path(args.ckpt).is_file():
        parser.error(
            "Restore weights/micro_grounder_v3.pt, supply --ckpt, or use agent_tool.py in UIA mode"
        )
    engine = LocalGrounderEngine(args.ckpt)

    if args.server:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                res = engine.execute_query(
                    target=req.get("target", ""),
                    use_uia=not req.get("no_uia", args.no_uia),
                    return_crop=bool(req.get("return_crop", False)),
                )
                res["task_id"] = req.get("task_id")
                print(json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as e:
                print(
                    json.dumps({"status": "error", "error": str(e)}, ensure_ascii=False), flush=True
                )
    else:
        res = engine.execute_query(target=args.target or "关闭", use_uia=not args.no_uia)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
