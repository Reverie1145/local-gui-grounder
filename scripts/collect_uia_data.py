"""Collect real Windows desktop GUI grounding samples via mss + UI Automation."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mss
import uiautomation as auto
from PIL import Image

INTERACTIVE_TYPES = {
    "ButtonControl": "button",
    "MenuItemControl": "menu_item",
    "TabItemControl": "tab",
    "ListItemControl": "list_item",
    "TreeItemControl": "tree_item",
    "HyperlinkControl": "link",
    "EditControl": "input",
    "ComboBoxControl": "dropdown",
    "CheckBoxControl": "checkbox",
    "RadioButtonControl": "radio",
    "SplitButtonControl": "button",
    "DocumentControl": "document",
    "TextControl": "text",
}


def capture_monitor(monitor_idx: int = 1, out_dir: Path = Path("data/raw")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    with mss.MSS() as sct:
        monitors = sct.monitors
        if monitor_idx >= len(monitors):
            monitor_idx = 1
        mon = monitors[monitor_idx]
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        img_path = out_dir / f"screen_{ts}.jpg"
        img.save(img_path, quality=92)
    return {
        "image_path": str(img_path),
        "timestamp": ts,
        "monitor": mon,
        "width": img.width,
        "height": img.height,
    }


def walk_uia_elements(
    mon: dict[str, int],
    max_depth: int = 7,
    max_elements: int = 400,
    max_seconds: float = 12.0,
) -> list[dict[str, Any]]:
    mx, my, mw, mh = mon["left"], mon["top"], mon["width"], mon["height"]
    elements: list[dict[str, Any]] = []
    seen = set()
    t0 = time.time()

    root = auto.GetRootControl()
    stack = [(root, 0, "")]

    while stack and len(elements) < max_elements and (time.time() - t0) < max_seconds:
        ctrl, depth, win_title = stack.pop()
        if depth > max_depth:
            continue
        try:
            ctype = ctrl.ControlTypeName
            if depth == 1:
                if ctrl.IsOffscreen:
                    continue
                win_title = (ctrl.Name or "").strip()

            rect = ctrl.BoundingRectangle
            if rect is not None and not ctrl.IsOffscreen:
                x1 = max(mx, rect.left)
                y1 = max(my, rect.top)
                x2 = min(mx + mw, rect.right)
                y2 = min(my + mh, rect.bottom)
                w = x2 - x1
                h = y2 - y1
                name = (ctrl.Name or "").strip()
                if (
                    ctype in INTERACTIVE_TYPES
                    and w >= 12
                    and h >= 10
                    and w < mw * 0.92
                    and h < mh * 0.92
                    and name
                    and len(name) <= 48
                ):
                    nx1 = round((x1 - mx) / mw * 1000)
                    ny1 = round((y1 - my) / mh * 1000)
                    nx2 = round((x2 - mx) / mw * 1000)
                    ny2 = round((y2 - my) / mh * 1000)
                    key = (name, ctype, nx1 // 4, ny1 // 4, nx2 // 4, ny2 // 4)
                    if key not in seen:
                        seen.add(key)
                        elements.append(
                            {
                                "name": name,
                                "type": INTERACTIVE_TYPES[ctype],
                                "raw_type": ctype,
                                "bbox_norm": [nx1, ny1, nx2, ny2],
                                "center_norm": [(nx1 + nx2) // 2, (ny1 + ny2) // 2],
                                "bbox_px": [int(x1 - mx), int(y1 - my), int(x2 - mx), int(y2 - my)],
                                "window": win_title[:40],
                            }
                        )

            if depth < max_depth:
                children = ctrl.GetChildren()
                # Push in reverse for natural top-down order
                for ch in reversed(children[:80]):
                    stack.append((ch, depth + 1, win_title))
        except Exception:
            continue

    return elements


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/raw")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--max-elements", type=int, default=400)
    parser.add_argument("--monitor", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "uia_samples.jsonl"

    total_elems = 0
    with open(jsonl_path, "a", encoding="utf-8") as f:
        for i in range(args.samples):
            cap = capture_monitor(args.monitor, out_dir)
            elems = walk_uia_elements(
                cap["monitor"],
                max_depth=args.max_depth,
                max_elements=args.max_elements,
            )
            record = {
                "image_path": cap["image_path"],
                "width": cap["width"],
                "height": cap["height"],
                "timestamp": cap["timestamp"],
                "elements": elems,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_elems += len(elems)
            print(
                f"[{i + 1}/{args.samples}] captured {cap['width']}x{cap['height']} -> {len(elems)} UI elements ({cap['image_path']})"
            )
            if i + 1 < args.samples:
                time.sleep(args.interval)

    print(f"Done. Total elements recorded: {total_elems} -> {jsonl_path}")


if __name__ == "__main__":
    main()
