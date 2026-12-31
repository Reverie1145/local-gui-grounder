"""Train a text-conditioned GUI grounder from scratch.

Training pipeline:
  - Pre-rendered diverse RAM pool of synthetic desktop frames
  - Separate held-out validation pool (unseen layouts) + optional real UIA frames
  - OneCycleLR schedule, focal-sharpened spatial softmax KL loss + balanced presence loss
  - Saves full architecture config (base_c, text_dim, img_w, img_h) in checkpoint
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from model import MicroGrounder, count_params, encode_text
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

UI_LABELS = [
    ("保存", "save", "button"),
    ("取消", "cancel", "button"),
    ("确定", "ok", "button"),
    ("关闭", "close", "button"),
    ("最小化", "minimize", "button"),
    ("最大化", "maximize", "button"),
    ("删除", "delete", "button"),
    ("新建", "new", "button"),
    ("打开", "open", "button"),
    ("导出", "export", "button"),
    ("导入", "import", "button"),
    ("设置", "settings", "menu"),
    ("搜索", "search", "input"),
    ("发送", "send", "button"),
    ("刷新", "refresh", "button"),
    ("返回", "back", "button"),
    ("下一步", "next", "button"),
    ("上一步", "prev", "button"),
    ("提交", "submit", "button"),
    ("下载", "download", "button"),
    ("上传", "upload", "button"),
    ("复制", "copy", "button"),
    ("粘贴", "paste", "button"),
    ("编辑", "edit", "button"),
    ("登录", "login", "button"),
    ("退出", "logout", "menu"),
    ("帮助", "help", "menu"),
    ("文件", "file", "menu"),
    ("视图", "view", "menu"),
    ("工具", "tools", "menu"),
    ("网络", "network", "tab"),
    ("系统", "system", "tab"),
    ("账户", "account", "tab"),
    ("历史", "history", "tab"),
    ("应用", "apply", "button"),
    ("重置", "reset", "button"),
    ("继续", "continue", "button"),
    ("停止", "stop", "button"),
    ("运行", "run", "button"),
    ("调试", "debug", "tab"),
    ("终端", "terminal", "tab"),
    ("控制台", "console", "tab"),
    ("插件", "plugins", "menu"),
    ("模型", "model", "tab"),
    ("训练", "train", "button"),
    ("保存草稿", "save draft", "button"),
    ("确认删除", "confirm delete", "button"),
    ("检查更新", "check update", "button"),
    ("深色模式", "dark mode", "checkbox"),
    ("自动保存", "auto save", "checkbox"),
    ("首页", "home", "tab"),
    ("消息", "messages", "tab"),
    ("文档", "docs", "menu"),
    ("项目", "projects", "menu"),
    ("收藏", "bookmark", "button"),
    ("分享", "share", "button"),
    ("重命名", "rename", "menu"),
    ("属性", "properties", "menu"),
    ("全选", "select all", "button"),
    ("筛选", "filter", "button"),
]


def load_font(size: int = 13):
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_CACHE: dict[int, Any] = {}


def get_font(size: int):
    if size not in FONT_CACHE:
        FONT_CACHE[size] = load_font(size)
    return FONT_CACHE[size]


def render_synth_desktop(
    w: int = 448, h: int = 288, rng: random.Random | None = None
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if rng is None:
        rng = random.Random()

    dark = rng.random() < 0.65
    if dark:
        bg = (rng.randint(18, 30), rng.randint(20, 32), rng.randint(26, 42))
        win_bg = (rng.randint(28, 42), rng.randint(30, 46), rng.randint(36, 54))
        bar_bg = (rng.randint(22, 34), rng.randint(24, 36), rng.randint(30, 44))
        fg = (rng.randint(220, 248), rng.randint(220, 248), rng.randint(225, 250))
        border = (68, 76, 94)
        accent = rng.choice([(59, 130, 246), (16, 185, 129), (139, 92, 246), (245, 158, 11)])
    else:
        bg = (rng.randint(212, 232), rng.randint(218, 236), rng.randint(228, 244))
        win_bg = (rng.randint(245, 255), rng.randint(245, 255), rng.randint(247, 255))
        bar_bg = (rng.randint(228, 238), rng.randint(230, 240), rng.randint(235, 244))
        fg = (rng.randint(18, 40), rng.randint(20, 42), rng.randint(26, 48))
        border = (178, 186, 200)
        accent = rng.choice([(37, 99, 235), (5, 150, 105), (124, 58, 237), (217, 119, 6)])

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    pool = list(UI_LABELS)
    rng.shuffle(pool)
    idx = 0
    elements: list[dict[str, Any]] = []

    def next_label():
        nonlocal idx
        if idx >= len(pool):
            return None
        item = pool[idx]
        idx += 1
        return item

    def place_widget(x1: int, y1: int, x2: int, y2: int, item, primary: bool = False):
        zh, en, wtype = item
        use_en = rng.random() < 0.25
        label = en.title() if use_en else zh
        fsize = rng.randint(12, 14)
        font = get_font(fsize)

        if wtype == "input":
            fill = (14, 16, 22) if dark else (255, 255, 255)
            draw.rounded_rectangle([x1, y1, x2, y2], radius=4, fill=fill, outline=border, width=1)
        elif primary:
            draw.rounded_rectangle([x1, y1, x2, y2], radius=4, fill=accent, outline=accent, width=1)
        elif wtype == "tab":
            fill = win_bg if rng.random() < 0.5 else bar_bg
            draw.rectangle([x1, y1, x2, y2], fill=fill, outline=border, width=1)
        elif wtype == "checkbox":
            draw.rectangle([x1, y1 + 4, x1 + 11, y1 + 15], outline=fg, width=1)
            if rng.random() < 0.5:
                draw.rectangle([x1 + 2, y1 + 6, x1 + 9, y1 + 13], fill=accent)
        else:
            btn_fill = (
                (rng.randint(44, 62), rng.randint(48, 66), rng.randint(58, 78))
                if dark
                else (232, 236, 244)
            )
            draw.rounded_rectangle(
                [x1, y1, x2, y2], radius=3, fill=btn_fill, outline=border, width=1
            )

        text_color = (255, 255, 255) if primary else fg
        tx = x1 + (15 if wtype == "checkbox" else 5)
        ty = y1 + max(1, (y2 - y1 - fsize) // 2 - 1)
        draw.text((tx, ty), label, fill=text_color, font=font)

        if use_en:
            queries = [en, f"click {en}", f"{en} {wtype}"]
        else:
            queries = [zh, f"点击{zh}", f"点击{zh}按钮" if wtype == "button" else f"打开{zh}"]

        elements.append(
            {
                "name": label,
                "raw_zh": zh,
                "raw_en": en,
                "queries": queries,
                "bbox": [x1 / w, y1 / h, x2 / w, y2 / h],
                "center": [(x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h)],
            }
        )

    wx1 = rng.randint(4, 28)
    wy1 = rng.randint(4, 20)
    wx2 = w - rng.randint(4, 26)
    wy2 = h - rng.randint(24, 30)
    draw.rectangle([wx1, wy1, wx2, wy2], fill=win_bg, outline=border, width=1)

    tb_h = 28
    draw.rectangle([wx1, wy1, wx2, wy1 + tb_h], fill=bar_bg, outline=border, width=1)
    bx = wx2 - 6
    for _ in range(3):
        item = next_label()
        if item and bx - 64 > wx1 + 40:
            place_widget(bx - 60, wy1 + 3, bx, wy1 + tb_h - 3, item)
            bx -= 66

    row_y = wy1 + tb_h + 6
    cx = wx1 + 8
    for j in range(rng.randint(3, 5)):
        item = next_label()
        if not item:
            break
        bw = rng.randint(66, 86)
        if cx + bw > wx2 - 8:
            break
        place_widget(cx, row_y, cx + bw, row_y + 24, item, primary=(j == 0 and rng.random() < 0.35))
        cx += bw + rng.randint(6, 12)

    content_x1 = wx1 + 8
    if rng.random() < 0.65:
        sb_w = rng.randint(76, 94)
        draw.rectangle(
            [wx1 + 1, row_y + 30, wx1 + sb_w, wy2 - 2], fill=bar_bg, outline=border, width=1
        )
        sy = row_y + 36
        for _ in range(rng.randint(3, 5)):
            item = next_label()
            if not item or sy + 24 > wy2 - 6:
                break
            place_widget(wx1 + 6, sy, wx1 + sb_w - 6, sy + 22, item)
            sy += rng.randint(28, 34)
        content_x1 = wx1 + sb_w + 10

    gy = row_y + 36
    while gy + 26 < wy2 - 12:
        gx = content_x1
        for _ in range(rng.randint(2, 4)):
            item = next_label()
            if not item:
                break
            bw = rng.randint(68, 94)
            bh = rng.randint(22, 26)
            if gx + bw > wx2 - 8:
                break
            place_widget(gx, gy, gx + bw, gy + bh, item, primary=(rng.random() < 0.18))
            gx += bw + rng.randint(8, 16)
        gy += rng.randint(32, 42)

    draw.rectangle([0, h - 24, w, h], fill=bar_bg, outline=border, width=1)
    tx = 10
    for _ in range(rng.randint(2, 4)):
        item = next_label()
        if not item or tx + 72 > w - 10:
            break
        place_widget(tx, h - 22, tx + 66, h - 2, item)
        tx += 74

    # Store compact uint8 HWC array in RAM (only ~380 KB per frame!)
    return np.asarray(img, dtype=np.uint8), elements


def make_gaussian_heatmap(
    hm_h: int, hm_w: int, cx: float, cy: float, bw: float, bh: float
) -> np.ndarray:
    xs = np.linspace(0.5 / hm_w, 1.0 - 0.5 / hm_w, hm_w, dtype=np.float32)
    ys = np.linspace(0.5 / hm_h, 1.0 - 0.5 / hm_h, hm_h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    sx = max(0.018, min(0.060, bw * 0.30))
    sy = max(0.022, min(0.070, bh * 0.30))
    return np.exp(-0.5 * (((xv - cx) / sx) ** 2 + ((yv - cy) / sy) ** 2)).astype(np.float32)


class PooledGUIDataset(Dataset):
    def __init__(
        self,
        pool: list[tuple[np.ndarray, list[dict[str, Any]]]],
        num_samples: int,
        img_w: int,
        img_h: int,
        real_records: list[dict[str, Any]] | None = None,
        real_prob: float = 0.0,
        neg_prob: float = 0.25,
        seed: int = 42,
        is_val: bool = False,
    ):
        self.pool = pool
        self.num_samples = num_samples
        self.img_w = img_w
        self.img_h = img_h
        self.real_records = real_records or []
        self.real_prob = real_prob
        self.neg_prob = neg_prob
        self.seed = seed
        self.is_val = is_val

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 7919) if self.is_val else random.Random()
        use_real = bool(self.real_records) and (rng.random() < self.real_prob)

        if use_real:
            rec = rng.choice(self.real_records)
            img_u8 = rec["_arr"]
            elems = rec["elements"]
            is_neg = rng.random() < self.neg_prob
            if is_neg:
                present = 0.0
                existing = {e["name"].lower() for e in elems}
                cands = [zh for zh, en, _ in UI_LABELS if zh not in existing and en not in existing]
                query = rng.choice(cands) if cands else "不存在的幽灵按钮"
                cx, cy, bw, bh, bbox = 0.5, 0.5, 0.05, 0.05, [0.0, 0.0, 0.0, 0.0]
            else:
                present = 1.0
                e = rng.choice(elems)
                nx1, ny1, nx2, ny2 = e["bbox_norm"]
                bbox = [nx1 / 1000.0, ny1 / 1000.0, nx2 / 1000.0, ny2 / 1000.0]
                cx = (bbox[0] + bbox[2]) * 0.5
                cy = (bbox[1] + bbox[3]) * 0.5
                bw = max(0.01, bbox[2] - bbox[0])
                bh = max(0.01, bbox[3] - bbox[1])
                query = e["name"] if self.is_val else rng.choice([e["name"], f"点击{e['name']}"])
        else:
            img_u8, elems = self.pool[rng.randrange(len(self.pool))]
            is_neg = (not elems) or (rng.random() < self.neg_prob)
            if is_neg:
                present = 0.0
                used_zh = {e["raw_zh"] for e in elems}
                unused = [item for item in UI_LABELS if item[0] not in used_zh]
                if unused:
                    zh, en, _ = rng.choice(unused)
                    query = en if rng.random() < 0.25 else zh
                else:
                    query = "不存在的按钮"
                cx, cy, bw, bh, bbox = 0.5, 0.5, 0.05, 0.05, [0.0, 0.0, 0.0, 0.0]
            else:
                present = 1.0
                e = rng.choice(elems)
                bbox = e["bbox"]
                cx, cy = e["center"]
                bw = max(0.01, bbox[2] - bbox[0])
                bh = max(0.01, bbox[3] - bbox[1])
                query = e["queries"][0] if self.is_val else rng.choice(e["queries"])

        arr = img_u8.astype(np.float32) * (1.0 / 255.0)
        if not self.is_val and rng.random() < 0.35:
            gain = rng.uniform(0.92, 1.08)
            bias = rng.uniform(-0.03, 0.03)
            arr = np.clip(arr * gain + bias, 0.0, 1.0)
        img_t = torch.from_numpy(arr).permute(2, 0, 1)

        hm_h, hm_w = (self.img_h + 3) // 4, (self.img_w + 3) // 4
        hm = (
            make_gaussian_heatmap(hm_h, hm_w, cx, cy, bw, bh)
            if present > 0.5
            else np.zeros((hm_h, hm_w), dtype=np.float32)
        )

        return {
            "img": img_t,
            "text_ids": torch.tensor(encode_text(query), dtype=torch.long),
            "hm": torch.from_numpy(hm).unsqueeze(0),
            "xy": torch.tensor([cx, cy], dtype=torch.float32),
            "bbox": torch.tensor(bbox, dtype=torch.float32),
            "present": torch.tensor(present, dtype=torch.float32),
        }


def compute_loss(hm_logits, pred_xy, presence_logit, batch):
    target_hm = batch["hm"]
    target_xy = batch["xy"]
    target_p = batch["present"]
    pos_mask = target_p > 0.5

    if pos_mask.any():
        hm_pos = hm_logits[pos_mask].view(-1, hm_logits.shape[-2] * hm_logits.shape[-1])
        t_pos = target_hm[pos_mask].view(-1, target_hm.shape[-2] * target_hm.shape[-1])
        t_prob = t_pos / (t_pos.sum(dim=-1, keepdim=True) + 1e-6)
        log_p = F.log_softmax(hm_pos, dim=-1)
        hm_loss = -(t_prob * log_p).sum(dim=-1).mean()
        coord_loss = F.smooth_l1_loss(pred_xy[pos_mask], target_xy[pos_mask], beta=0.01)
    else:
        hm_loss = hm_logits.sum() * 0.0
        coord_loss = hm_logits.sum() * 0.0

    pres_weight = torch.where(pos_mask, 1.0, 2.0)
    pres_loss = F.binary_cross_entropy_with_logits(presence_logit, target_p, weight=pres_weight)
    return hm_loss * 1.2 + coord_loss * 15.0 + pres_loss * 1.5


@torch.no_grad()
def evaluate(model: MicroGrounder, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    pos_total = pos_hit_bbox = neg_total = neg_ok = pos_ok = 0
    pos_dist_sum = 0.0

    for batch in loader:
        img = batch["img"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        xy = batch["xy"].to(device, non_blocking=True)
        bbox = batch["bbox"].to(device, non_blocking=True)
        present = batch["present"].to(device, non_blocking=True)

        with torch.amp.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            hm_logits, _, pres_logit = model(img, text_ids)

        B, _, H, W = hm_logits.shape
        idx = hm_logits.view(B, -1).argmax(dim=-1)
        py = (idx // W).float().add(0.5) / H
        px = (idx % W).float().add(0.5) / W
        pred_p = torch.sigmoid(pres_logit) >= 0.5

        for i in range(B):
            if present[i] > 0.5:
                pos_total += 1
                if pred_p[i].item():
                    pos_ok += 1
                x, y = px[i].item(), py[i].item()
                x1, y1, x2, y2 = bbox[i].tolist()
                if pred_p[i].item() and x1 <= x <= x2 and y1 <= y <= y2:
                    pos_hit_bbox += 1
                pos_dist_sum += math.hypot(
                    (x - xy[i, 0].item()) * 1000.0, (y - xy[i, 1].item()) * 1000.0
                )
            else:
                neg_total += 1
                if not pred_p[i].item():
                    neg_ok += 1

    return {
        "hit_bbox": pos_hit_bbox / max(1, pos_total),
        "dist_1000": pos_dist_sum / max(1, pos_total),
        "pos_recall": pos_ok / max(1, pos_total),
        "neg_reject": neg_ok / max(1, neg_total),
    }


@torch.no_grad()
def benchmark_latency(
    model: MicroGrounder, device: torch.device, img_w: int, img_h: int, iters: int = 120
) -> float:
    model.eval()
    img = torch.randn(1, 3, img_h, img_w, device=device)
    t = torch.tensor([encode_text("点击保存按钮")], dtype=torch.long, device=device)
    for _ in range(25):
        with torch.amp.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            _ = model(img, t)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            _ = model(img, t)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--train-pool", type=int, default=900)
    parser.add_argument("--val-pool", type=int, default=150)
    parser.add_argument("--train-samples", type=int, default=3200)
    parser.add_argument("--val-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--base-c", type=int, default=64)
    parser.add_argument("--text-dim", type=int, default=256)
    parser.add_argument("--img-w", type=int, default=448)
    parser.add_argument("--img-h", type=int, default=288)
    parser.add_argument(
        "--real-jsonl", type=Path, help="Optional, explicitly selected UIA examples"
    )
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--benchmark", action="store_true", help="Measure single-frame latency after training"
    )
    args = parser.parse_args()
    if args.text_dim < 2 or args.text_dim % 2:
        parser.error("text-dim must be a positive even number")
    if (
        min(
            args.epochs,
            args.train_pool,
            args.val_pool,
            args.train_samples,
            args.val_samples,
            args.batch_size,
        )
        < 1
    ):
        parser.error("pool sizes, sample counts, batch size and epochs must be positive")
    if args.real_jsonl is not None and not args.real_jsonl.is_file():
        parser.error("UIA sample file not found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | Size: {args.img_w}x{args.img_h} | base_c={args.base_c} | text_dim={args.text_dim}"
    )

    t_pool = time.time()
    rng_tr = random.Random(12345)
    rng_va = random.Random(54321)
    train_pool = [
        render_synth_desktop(args.img_w, args.img_h, rng_tr) for _ in range(args.train_pool)
    ]
    val_pool = [render_synth_desktop(args.img_w, args.img_h, rng_va) for _ in range(args.val_pool)]
    print(
        f"Pre-rendered {len(train_pool)} train + {len(val_pool)} unseen val desktop frames in {time.time() - t_pool:.1f}s"
    )

    real_records = []
    real_path = args.real_jsonl
    if real_path is not None:
        with open(real_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("elements") and os.path.exists(rec["image_path"]):
                        img = (
                            Image.open(rec["image_path"])
                            .convert("RGB")
                            .resize((args.img_w, args.img_h), Image.BILINEAR)
                        )
                        rec["_arr"] = np.asarray(img, dtype=np.uint8)
                        real_records.append(rec)
    print(f"Real UIA frames loaded: {len(real_records)}")

    train_ds = PooledGUIDataset(
        train_pool,
        args.train_samples,
        args.img_w,
        args.img_h,
        real_records,
        real_prob=0.10,
        neg_prob=0.25,
        seed=42,
        is_val=False,
    )
    val_synth_ds = PooledGUIDataset(
        val_pool,
        args.val_samples,
        args.img_w,
        args.img_h,
        None,
        real_prob=0.0,
        neg_prob=0.25,
        seed=9999,
        is_val=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_synth_loader = DataLoader(
        val_synth_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = MicroGrounder(text_dim=args.text_dim, base_c=args.base_c).to(device)
    print(f"MicroGrounder v3 params: {count_params(model) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.12
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_hit = -1.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        e_t0 = time.time()
        for batch in train_loader:
            img = batch["img"].to(device, non_blocking=True)
            text_ids = batch["text_ids"].to(device, non_blocking=True)
            batch_gpu = {
                k: v.to(device, non_blocking=True)
                for k, v in batch.items()
                if k not in ("img", "text_ids")
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
            ):
                hm_logits, pred_xy, pres_logit = model(img, text_ids)
                loss = compute_loss(hm_logits, pred_xy, pres_logit, batch_gpu)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()

        m = evaluate(model, val_synth_loader, device)
        vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
        avg_loss = loss_sum / max(1, len(train_loader))

        print(
            f"Ep {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"Hit@BBox={m['hit_bbox'] * 100:5.1f}% | "
            f"Err={m['dist_1000']:5.1f} | "
            f"PosRec={m['pos_recall'] * 100:5.1f}% | "
            f"NegRej={m['neg_reject'] * 100:5.1f}% | "
            f"VRAM={vram_mb:.0f}MB | {time.time() - e_t0:.1f}s"
        )

        score = m["hit_bbox"] * 0.70 + m["pos_recall"] * 0.15 + m["neg_reject"] * 0.15
        if score > best_hit:
            best_hit = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "img_w": args.img_w,
                    "img_h": args.img_h,
                    "base_c": args.base_c,
                    "text_dim": args.text_dim,
                    "epoch": epoch,
                    "metrics": m,
                },
                out_dir / "micro_grounder_best.pt",
            )

    print(f"\nTraining finished in {time.time() - t_start:.1f}s")
    print(
        f"Best composite score: {best_hit * 100:.2f}% | Saved: {out_dir / 'micro_grounder_best.pt'}"
    )
    if args.benchmark:
        lat_ms = benchmark_latency(model, device, args.img_w, args.img_h)
        print(f"Single-frame latency ({device}, batch=1): {lat_ms:.2f} ms")


if __name__ == "__main__":
    main()
