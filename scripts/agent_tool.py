"""Local desktop framework. No pretrained weights or task definitions are bundled."""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import native_input as ni
import numpy as np
import torch
import win32gui
import win32process
from collect_uia_data import walk_uia_elements
from infer_client import LocalGrounderEngine, grab_screen, try_uia_fast_path
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_CKPT = PROJECT_DIR / "checkpoints" / "micro_grounder_best.pt"
DEFAULT_DATA_JSONL = PROJECT_DIR / "data" / "raw" / "uia_samples.jsonl"


def image_diff_ratio(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.resize((160, 100), Image.BILINEAR), dtype=np.int16)
    b = np.asarray(img_b.resize((160, 100), Image.BILINEAR), dtype=np.int16)
    return float((np.abs(a - b).mean(axis=-1) > 12).mean())


def encode_jpeg_b64(img: Image.Image, max_width: int = 1280, quality: int = 78) -> str:
    if img.width > max_width:
        nh = int(img.height * (max_width / img.width))
        img = img.resize((max_width, nh), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class AgentRuntime:
    def __init__(
        self, ckpt_path: Path = DEFAULT_CKPT, device: str = "cuda", pid: int | None = None
    ):
        self.pid = pid
        self.ckpt_path = Path(ckpt_path)
        self.device = device
        self._engine: LocalGrounderEngine | None = None

    @property
    def engine(self) -> LocalGrounderEngine:
        if self._engine is None:
            self._engine = LocalGrounderEngine(str(self.ckpt_path), device=self.device)
        return self._engine

    def status(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        vram_free_mb = vram_total_mb = 0
        gpu_name = "cpu"
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            vram_free_mb = round(free / 1e6)
            vram_total_mb = round(total / 1e6)
        ckpt_mb = round(self.ckpt_path.stat().st_size / 1e6, 2) if self.ckpt_path.exists() else 0.0
        return {
            "status": "ok",
            "gpu": gpu_name,
            "cuda": cuda_ok,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
            "ckpt_exists": self.ckpt_path.exists(),
            "ckpt_path": str(self.ckpt_path),
            "ckpt_mb": ckpt_mb,
            "model_loaded": self._engine is not None,
            "input_pid": self.pid,
            "input_driver": "win32_sendinput",
            "capabilities": [
                "locate",
                "click",
                "click_xy",
                "mouse_move",
                "mouse_down",
                "mouse_up",
                "drag",
                "scroll",
                "key_down",
                "key_up",
                "key_hold",
                "hotkey",
                "type",
                "wait_change",
                "batch",
                "release_all",
                "screenshot",
                "list_elements",
                "collect",
            ],
        }

    def locate(
        self,
        target: str,
        mode: str = "hybrid",
        conf_thresh: float = 0.5,
        monitor_idx: int = 1,
        return_crop: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if (
            not isinstance(target, str)
            or not target.strip()
            or mode not in ("uia", "visual", "hybrid")
        ):
            raise ValueError("Supply a non-empty target and a valid mode")
        if not 0 <= conf_thresh <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        img, mon = grab_screen(monitor_idx)
        res = None
        if mode in ("hybrid", "uia"):
            hit = try_uia_fast_path(target, mon, max_depth=8, timeout_s=0.45)
            if hit and hit["confidence"] >= conf_thresh:
                res = {"status": "ok", "method": "uia_fast_path", **hit}
        if res is None and mode in ("hybrid", "visual"):
            if self.ckpt_path.is_file():
                res = self.engine.predict_visual(img, target, mon, conf_thresh=conf_thresh)
            elif mode == "visual":
                res = {
                    "status": "missing_checkpoint",
                    "coord_px": None,
                    "coord_norm": None,
                    "error": "Train the model locally or supply --ckpt",
                }
            else:
                res = {
                    "status": "not_found",
                    "method": "uia",
                    "coord_px": None,
                    "coord_norm": None,
                    "confidence": 0.0,
                    "visual_available": False,
                }
        if res is None:
            res = {
                "status": "not_found",
                "method": mode,
                "coord_px": None,
                "coord_norm": None,
                "confidence": 0.0,
            }
        res["target"] = target
        res["mode"] = mode
        res["screen_size"] = [img.width, img.height]
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if return_crop and res.get("coord_norm"):
            nx, ny = res["coord_norm"]
            cx = int(nx / 1000.0 * img.width)
            cy = int(ny / 1000.0 * img.height)
            box = (
                max(0, cx - 180),
                max(0, cy - 110),
                min(img.width, cx + 180),
                min(img.height, cy + 110),
            )
            res["crop_b64"] = encode_jpeg_b64(img.crop(box), max_width=360, quality=82)
        return res

    def click(
        self,
        target: str,
        mode: str = "hybrid",
        button: str = "left",
        count: int = 1,
        conf_thresh: float = 0.5,
        monitor_idx: int = 1,
        settle_s: float = 0.25,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        img_before, _ = grab_screen(monitor_idx)
        loc = self.locate(target, mode=mode, conf_thresh=conf_thresh, monitor_idx=monitor_idx)
        if loc["status"] != "ok" or not loc.get("coord_px"):
            return loc
        cx, cy = loc["coord_px"]
        self._guard((cx, cy))
        ni.click(cx, cy, button=button, count=count)
        if settle_s > 0:
            time.sleep(settle_s)
        img_after, _ = grab_screen(monitor_idx)
        diff = round(image_diff_ratio(img_before, img_after), 4)
        loc["action"] = f"click_{button}x{count}"
        loc["diff_ratio"] = diff
        loc["screen_changed"] = diff > 0.008
        loc["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return loc

    def click_xy(
        self,
        x: int,
        y: int,
        button: str = "left",
        count: int = 1,
        monitor_idx: int = 1,
        verify: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        img_before = grab_screen(monitor_idx)[0] if verify else None
        self._guard((x, y))
        ni.click(x, y, button=button, count=count)
        res: dict[str, Any] = {
            "status": "ok",
            "method": "sendinput_xy",
            "coord_px": [int(x), int(y)],
            "action": f"click_{button}x{count}",
        }
        if verify and img_before is not None:
            time.sleep(0.2)
            diff = round(image_diff_ratio(img_before, grab_screen(monitor_idx)[0]), 4)
            res["diff_ratio"] = diff
            res["screen_changed"] = diff > 0.008
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def drag(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        monitor_idx = int(req.get("monitor", 1))
        mode = req.get("mode", "hybrid")
        conf = float(req.get("conf_thresh", 0.5))

        if req.get("from_target"):
            r1 = self.locate(
                req["from_target"], mode=mode, conf_thresh=conf, monitor_idx=monitor_idx
            )
            if r1["status"] != "ok":
                return r1
            x1, y1 = r1["coord_px"]
        else:
            x1, y1 = int(req["x1"]), int(req["y1"])

        if req.get("to_target"):
            r2 = self.locate(req["to_target"], mode=mode, conf_thresh=conf, monitor_idx=monitor_idx)
            if r2["status"] != "ok":
                return r2
            x2, y2 = r2["coord_px"]
        else:
            x2, y2 = int(req["x2"]), int(req["y2"])

        img_before = grab_screen(monitor_idx)[0]
        self._guard((x1, y1))
        self._guard((x2, y2))
        ni.drag(
            x1,
            y1,
            x2,
            y2,
            button=req.get("button", "left"),
            duration_ms=int(req.get("duration_ms", 120)),
            steps=int(req.get("steps", 16)),
        )
        time.sleep(0.15)
        diff = round(image_diff_ratio(img_before, grab_screen(monitor_idx)[0]), 4)
        return {
            "status": "ok",
            "action": "drag",
            "method": "sendinput_drag",
            "from_px": [x1, y1],
            "to_px": [x2, y2],
            "diff_ratio": diff,
            "screen_changed": diff > 0.008,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def wait_change(
        self,
        timeout_ms: int = 2000,
        threshold: float = 0.01,
        poll_ms: int = 25,
        monitor_idx: int = 1,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        base = grab_screen(monitor_idx)[0]
        deadline = t0 + timeout_ms / 1000.0
        while time.perf_counter() < deadline:
            time.sleep(poll_ms / 1000.0)
            diff = image_diff_ratio(base, grab_screen(monitor_idx)[0])
            if diff >= threshold:
                return {
                    "status": "ok",
                    "action": "wait_change",
                    "changed": True,
                    "diff_ratio": round(diff, 4),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        return {
            "status": "timeout",
            "action": "wait_change",
            "changed": False,
            "diff_ratio": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def list_elements(self, monitor_idx: int = 1, max_elements: int = 80) -> dict[str, Any]:
        t0 = time.perf_counter()
        img, mon = grab_screen(monitor_idx)
        elems = walk_uia_elements(mon, max_depth=8, max_elements=max_elements, max_seconds=3.0)
        return {
            "status": "ok",
            "screen_size": [img.width, img.height],
            "count": len(elems),
            "elements": elems,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def collect_frame(self, monitor_idx: int = 1) -> dict[str, Any]:
        t0 = time.perf_counter()
        out_dir = DEFAULT_DATA_JSONL.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        img, mon = grab_screen(monitor_idx)
        ts = int(time.time() * 1000)
        img_path = out_dir / f"screen_{ts}.jpg"
        img.save(img_path, quality=92)
        elems = walk_uia_elements(mon, max_depth=8, max_elements=300, max_seconds=8.0)
        rec = {
            "image_path": str(img_path),
            "width": img.width,
            "height": img.height,
            "timestamp": ts,
            "elements": elems,
        }
        with open(DEFAULT_DATA_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {
            "status": "ok",
            "action": "collect",
            "image_path": str(img_path),
            "elements_captured": len(elems),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _guard(self, point=None):
        if not self.pid or self.pid < 1:
            raise PermissionError(
                "Input disabled. Start the runtime with --pid for the foreground app."
            )
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd or win32process.GetWindowThreadProcessId(hwnd)[1] != self.pid:
            raise PermissionError("Foreground PID mismatch")
        if point is not None:
            target = win32gui.WindowFromPoint(point)
            if not target or win32process.GetWindowThreadProcessId(target)[1] != self.pid:
                raise PermissionError("Point is outside the target application")

    def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        try:
            if not isinstance(req, dict):
                raise TypeError("Expected a JSON object")
            action = req.get("action", "status")
            if action in {
                "click",
                "click_xy",
                "drag",
                "mouse_move",
                "mouse_down",
                "mouse_up",
                "scroll",
                "key_down",
                "key_up",
                "key_hold",
                "hotkey",
                "type",
            }:
                self._guard()
                if action in ("scroll", "mouse_down"):
                    point = (
                        (int(req["x"]), int(req["y"]))
                        if action == "mouse_down" and "x" in req and "y" in req
                        else win32gui.GetCursorPos()
                    )
                    self._guard(point)
            return self._dispatch_inner(req)
        except Exception as exc:
            ni.release_all()
            return {
                "status": "blocked" if isinstance(exc, PermissionError) else "error",
                "error": str(exc),
            }

    def _dispatch_inner(self, req: dict[str, Any]) -> dict[str, Any]:
        action = req.get("action", "status")
        if action == "status":
            return self.status()
        if action == "locate":
            return self.locate(
                target=req.get("target", ""),
                mode=req.get("mode", "hybrid"),
                conf_thresh=float(req.get("conf_thresh", 0.5)),
                monitor_idx=int(req.get("monitor", 1)),
                return_crop=bool(req.get("return_crop", False)),
            )
        if action == "click":
            cnt = 2 if req.get("double") else int(req.get("count", 1))
            return self.click(
                target=req.get("target", ""),
                mode=req.get("mode", "hybrid"),
                button=req.get("button", "left"),
                count=cnt,
                conf_thresh=float(req.get("conf_thresh", 0.5)),
                monitor_idx=int(req.get("monitor", 1)),
                settle_s=float(req.get("settle_s", 0.25)),
            )
        if action == "click_xy":
            cnt = 2 if req.get("double") else int(req.get("count", 1))
            return self.click_xy(
                x=int(req["x"]),
                y=int(req["y"]),
                button=req.get("button", "left"),
                count=cnt,
                monitor_idx=int(req.get("monitor", 1)),
                verify=bool(req.get("verify", True)),
            )
        if action == "mouse_move":
            t0 = time.perf_counter()
            if req.get("relative", False):
                ni.move_rel(int(req.get("dx", 0)), int(req.get("dy", 0)))
                return {
                    "status": "ok",
                    "action": "mouse_move_rel",
                    "delta": [int(req.get("dx", 0)), int(req.get("dy", 0))],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            ni.move_abs(int(req["x"]), int(req["y"]))
            return {
                "status": "ok",
                "action": "mouse_move_abs",
                "coord_px": [int(req["x"]), int(req["y"])],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "mouse_down":
            t0 = time.perf_counter()
            ni.mouse_down(req.get("button", "left"), req.get("x"), req.get("y"))
            return {
                "status": "ok",
                "action": "mouse_down",
                "button": req.get("button", "left"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "mouse_up":
            t0 = time.perf_counter()
            ni.mouse_up(req.get("button", "left"))
            return {
                "status": "ok",
                "action": "mouse_up",
                "button": req.get("button", "left"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "drag":
            return self.drag(req)
        if action == "scroll":
            t0 = time.perf_counter()
            if "hdelta" in req and int(req["hdelta"]) != 0:
                ni.scroll(int(req["hdelta"]), horizontal=True)
            if "delta" in req or "hdelta" not in req:
                ni.scroll(int(req.get("delta", -360)), horizontal=False)
            return {
                "status": "ok",
                "action": "scroll",
                "delta": int(req.get("delta", -360)),
                "hdelta": int(req.get("hdelta", 0)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "key_down":
            t0 = time.perf_counter()
            ni.key_down(str(req["key"]))
            return {
                "status": "ok",
                "action": "key_down",
                "key": str(req["key"]),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "key_up":
            t0 = time.perf_counter()
            ni.key_up(str(req["key"]))
            return {
                "status": "ok",
                "action": "key_up",
                "key": str(req["key"]),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "key_hold":
            t0 = time.perf_counter()
            ni.key_hold(str(req["key"]), duration_ms=int(req.get("duration_ms", 200)))
            return {
                "status": "ok",
                "action": "key_hold",
                "key": str(req["key"]),
                "duration_ms": int(req.get("duration_ms", 200)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "hotkey":
            t0 = time.perf_counter()
            ni.hotkey(str(req.get("keys", "")), hold_ms=int(req.get("hold_ms", 25)))
            return {
                "status": "ok",
                "action": "hotkey",
                "keys": req.get("keys", ""),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "type":
            t0 = time.perf_counter()
            ni.type_unicode_direct(
                str(req.get("text", "")), press_enter=bool(req.get("enter", False))
            )
            return {
                "status": "ok",
                "action": "type",
                "chars": len(str(req.get("text", ""))),
                "method": "sendinput_unicode",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "sleep":
            ms = int(req.get("ms", 100))
            time.sleep(ms / 1000.0)
            return {"status": "ok", "action": "sleep", "ms": ms}
        if action == "wait_change":
            return self.wait_change(
                timeout_ms=int(req.get("timeout_ms", 2000)),
                threshold=float(req.get("threshold", 0.01)),
                poll_ms=int(req.get("poll_ms", 25)),
                monitor_idx=int(req.get("monitor", 1)),
            )
        if action == "batch":
            t0 = time.perf_counter()
            steps = req.get("steps", [])
            results = []
            for st in steps:
                r = self.dispatch(st)
                results.append(r)
                if r.get("status") != "ok":
                    break
            return {
                "status": results[-1]["status"] if results else "ok",
                "action": "batch",
                "steps_run": len(results),
                "results": results,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if action == "release_all":
            ni.release_all()
            return {"status": "ok", "action": "release_all"}
        if action == "list_elements":
            return self.list_elements(
                monitor_idx=int(req.get("monitor", 1)),
                max_elements=int(req.get("max_elements", 80)),
            )
        if action == "collect":
            return self.collect_frame(monitor_idx=int(req.get("monitor", 1)))
        if action == "screenshot":
            t0 = time.perf_counter()
            img, _ = grab_screen(int(req.get("monitor", 1)))
            out = req.get("out")
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                img.save(out, quality=85)
                return {
                    "status": "ok",
                    "path": str(out),
                    "size": [img.width, img.height],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            return {
                "status": "ok",
                "size": [img.width, img.height],
                "image_b64": encode_jpeg_b64(img, max_width=int(req.get("max_width", 1280))),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        return {"status": "error", "error": f"Unknown action: {action}"}


def main():
    parser = argparse.ArgumentParser(description="Local GUI Grounder Agent Tool (Win32 SendInput)")
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument(
        "--pid", type=int, help="Enable input only when this process is in the foreground"
    )
    parser.add_argument(
        "--server", action="store_true", help="Persistent JSON-Lines stdin/stdout loop"
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("status")
    sub.add_parser("release_all")
    sub.add_parser("collect")

    p_loc = sub.add_parser("locate")
    p_loc.add_argument("--target", required=True)
    p_loc.add_argument("--mode", choices=["hybrid", "visual", "uia"], default="hybrid")
    p_loc.add_argument("--conf", type=float, default=0.5)
    p_loc.add_argument("--return-crop", action="store_true")

    p_clk = sub.add_parser("click")
    p_clk.add_argument("--target", required=True)
    p_clk.add_argument("--mode", choices=["hybrid", "visual", "uia"], default="hybrid")
    p_clk.add_argument("--button", choices=["left", "right", "middle", "x1", "x2"], default="left")
    p_clk.add_argument("--count", type=int, default=1)
    p_clk.add_argument("--double", action="store_true")
    p_clk.add_argument("--conf", type=float, default=0.5)

    p_xy = sub.add_parser("click_xy")
    p_xy.add_argument("--x", type=int, required=True)
    p_xy.add_argument("--y", type=int, required=True)
    p_xy.add_argument("--button", choices=["left", "right", "middle", "x1", "x2"], default="left")
    p_xy.add_argument("--count", type=int, default=1)
    p_xy.add_argument("--double", action="store_true")

    p_mv = sub.add_parser("mouse_move")
    p_mv.add_argument("--x", type=int, default=0)
    p_mv.add_argument("--y", type=int, default=0)
    p_mv.add_argument("--dx", type=int, default=0)
    p_mv.add_argument("--dy", type=int, default=0)
    p_mv.add_argument("--relative", action="store_true")

    p_dr = sub.add_parser("drag")
    p_dr.add_argument("--x1", type=int, default=0)
    p_dr.add_argument("--y1", type=int, default=0)
    p_dr.add_argument("--x2", type=int, default=0)
    p_dr.add_argument("--y2", type=int, default=0)
    p_dr.add_argument("--from-target", dest="from_target", default="")
    p_dr.add_argument("--to-target", dest="to_target", default="")
    p_dr.add_argument("--button", choices=["left", "right", "middle"], default="left")
    p_dr.add_argument("--duration-ms", dest="duration_ms", type=int, default=120)
    p_dr.add_argument("--steps", type=int, default=16)

    p_kh = sub.add_parser("key_hold")
    p_kh.add_argument("--key", required=True)
    p_kh.add_argument("--duration-ms", dest="duration_ms", type=int, default=200)

    p_typ = sub.add_parser("type")
    p_typ.add_argument("--text", required=True)
    p_typ.add_argument("--enter", action="store_true")

    p_hk = sub.add_parser("hotkey")
    p_hk.add_argument("--keys", required=True)
    p_hk.add_argument("--hold-ms", dest="hold_ms", type=int, default=25)

    p_scr = sub.add_parser("scroll")
    p_scr.add_argument("--delta", type=int, default=-360)
    p_scr.add_argument("--hdelta", type=int, default=0)

    p_shot = sub.add_parser("screenshot")
    p_shot.add_argument("--out", type=str, default="")
    p_shot.add_argument("--max-width", type=int, default=1280)

    p_list = sub.add_parser("list_elements")
    p_list.add_argument("--max-elements", type=int, default=80)

    p_wc = sub.add_parser("wait_change")
    p_wc.add_argument("--timeout-ms", dest="timeout_ms", type=int, default=2000)
    p_wc.add_argument("--threshold", type=float, default=0.01)

    p_bat = sub.add_parser("batch")
    p_bat.add_argument("--json", required=True, help="JSON list of step dicts")

    args = parser.parse_args()
    rt = AgentRuntime(Path(args.ckpt), pid=args.pid)

    if args.server:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                res = rt.dispatch(req)
                if isinstance(req, dict) and "task_id" in req:
                    res["task_id"] = req["task_id"]
                print(json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as e:
                print(
                    json.dumps({"status": "error", "error": str(e)}, ensure_ascii=False), flush=True
                )
        return

    cmd = args.cmd or "status"
    payload: dict[str, Any] = {"action": cmd}
    if cmd == "batch":
        payload["steps"] = json.loads(args.json)
    else:
        for k, v in vars(args).items():
            if k in ("ckpt", "server", "pid", "cmd"):
                continue
            if k == "conf":
                payload["conf_thresh"] = v
            else:
                payload[k] = v
    print(json.dumps(rt.dispatch(payload), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        ni.release_all()
