"""MicroGrounder v3: text-conditioned visual GUI grounding model.

Upgrades over v2:
  - Glyph-preserving stride-1 stem conv before downsampling (keeps Chinese strokes crisp)
  - CoordConv (normalized x, y grid) at FPN fusion for sharper spatial localization
  - Multi-scale FiLM + dual cross-modal similarity (stride /8 and stride /4)
  - Supports both compact (base_c=48) and larger (base_c=64) configs
"""

import torch
import torch.nn.functional as F
from torch import nn

VOCAB_SIZE = 4096
MAX_TEXT_LEN = 32


def encode_text(text: str, max_len: int = MAX_TEXT_LEN) -> list[int]:
    """Fast deterministic char encoder supporting Chinese + English without external tokenizer."""
    text = (text or "").strip().lower()
    ids = []
    for ch in text[:max_len]:
        cp = ord(ch)
        if cp < 128:
            ids.append(cp + 1)
        else:
            h = 129 + ((cp * 2654435761) & 0xFFFFFFFF) % (VOCAB_SIZE - 129)
            ids.append(h)
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class ConvBNAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, g: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWResBlock(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c * 2)
        self.pw2 = nn.Conv2d(c * 2, c, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.act(self.bn2(self.pw1(h)))
        h = self.bn3(self.pw2(h))
        return self.act(x + h)


class FiLM(nn.Module):
    def __init__(self, text_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(text_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        gb = self.proj(text_emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, emb_dim: int = 128, out_dim: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(
            emb_dim, out_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1
        )
        self.attn = nn.Linear(out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != 0
        x = self.emb(ids)
        out, _ = self.gru(x)
        w = self.attn(out).squeeze(-1).masked_fill(~mask, -1e4)
        alpha = torch.softmax(w, dim=-1).unsqueeze(-1)
        pooled = (out * alpha).sum(dim=1)
        return self.norm(pooled)


class MicroGrounder(nn.Module):
    def __init__(self, text_dim: int = 256, base_c: int = 64):
        super().__init__()
        self.text_dim = text_dim
        self.base_c = base_c
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 3, base_c * 4  # 64, 128, 192, 256

        self.text_enc = TextEncoder(out_dim=text_dim)

        # Glyph-preserving stem: stride-1 first to keep crisp CJK stroke edges before /2 -> /4
        self.stem = nn.Sequential(
            ConvBNAct(3, c1 // 2, 3, s=1),
            ConvBNAct(c1 // 2, c1 // 2, 3, s=2),
            DWResBlock(c1 // 2),
            ConvBNAct(c1 // 2, c1, 3, s=2),
            DWResBlock(c1),
        )
        # /8
        self.stage2 = nn.Sequential(ConvBNAct(c1, c2, 3, s=2), DWResBlock(c2), DWResBlock(c2))
        # /16
        self.stage3 = nn.Sequential(
            ConvBNAct(c2, c3, 3, s=2), DWResBlock(c3), DWResBlock(c3, dilation=2)
        )
        # /32
        self.stage4 = nn.Sequential(ConvBNAct(c3, c4, 3, s=2), DWResBlock(c4))

        self.film1 = FiLM(text_dim, c1)
        self.film2 = FiLM(text_dim, c2)
        self.film3 = FiLM(text_dim, c3)
        self.film4 = FiLM(text_dim, c4)

        fpn_c = 128
        self.lat4 = ConvBNAct(c4, fpn_c, 1)
        self.lat3 = ConvBNAct(c3, fpn_c, 1)
        self.lat2 = ConvBNAct(c2, fpn_c, 1)
        self.lat1 = ConvBNAct(c1, fpn_c, 1)

        self.fuse3 = DWResBlock(fpn_c)
        self.fuse2 = DWResBlock(fpn_c)
        self.fuse1 = DWResBlock(fpn_c)

        # Dual-scale cross-modal spatial similarity (/8 and /4)
        self.text_to_p2 = nn.Linear(text_dim, fpn_c)
        self.text_to_p1 = nn.Linear(text_dim, fpn_c)

        # CoordConv (+2 channels) + 2 similarity maps (+2 channels)
        self.heatmap_head = nn.Sequential(
            ConvBNAct(fpn_c + 4, fpn_c // 2, 3),
            DWResBlock(fpn_c // 2),
            nn.Conv2d(fpn_c // 2, 1, 1),
        )

        # Presence head uses global avg+max similarity + global feature + text emb
        self.presence_head = nn.Sequential(
            nn.Linear(fpn_c + 4 + text_dim, 160),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(160, 1),
        )

    def forward(self, img: torch.Tensor, text_ids: torch.Tensor):
        t = self.text_enc(text_ids)

        f1 = self.film1(self.stem(img), t)  # /4
        f2 = self.film2(self.stage2(f1), t)  # /8
        f3 = self.film3(self.stage3(f2), t)  # /16
        f4 = self.film4(self.stage4(f3), t)  # /32

        p4 = self.lat4(f4)
        p3 = self.fuse3(
            self.lat3(f3)
            + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fuse2(
            self.lat2(f2)
            + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.fuse1(
            self.lat1(f1)
            + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        )

        # Dual-scale normalized cosine similarity
        t2 = F.normalize(self.text_to_p2(t), dim=-1).unsqueeze(-1).unsqueeze(-1)
        sim2 = (F.normalize(p2, dim=1) * t2).sum(dim=1, keepdim=True)
        sim2_up = F.interpolate(sim2, size=p1.shape[-2:], mode="bilinear", align_corners=False)

        t1 = F.normalize(self.text_to_p1(t), dim=-1).unsqueeze(-1).unsqueeze(-1)
        sim1 = (F.normalize(p1, dim=1) * t1).sum(dim=1, keepdim=True)

        # CoordConv channels in [-1, 1]
        B, _, H, W = p1.shape
        ys = torch.linspace(-1.0, 1.0, H, device=img.device, dtype=img.dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=img.device, dtype=img.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

        hm_logits = self.heatmap_head(torch.cat([p1, sim1, sim2_up, coords], dim=1))

        # Soft-argmax normalized coordinates in [0, 1]
        prob = torch.softmax(hm_logits.view(B, -1), dim=-1).view(B, H, W)
        ys01 = torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=img.device, dtype=img.dtype)
        xs01 = torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=img.device, dtype=img.dtype)
        pred_x = (prob.sum(dim=1) * xs01).sum(dim=-1)
        pred_y = (prob.sum(dim=2) * ys01).sum(dim=-1)
        pred_xy = torch.stack([pred_x, pred_y], dim=-1)

        # Presence logit
        g_feat = p1.mean(dim=(2, 3))
        max_hm = hm_logits.view(B, -1).max(dim=-1, keepdim=True).values
        mean_hm = hm_logits.view(B, -1).mean(dim=-1, keepdim=True)
        max_s1 = sim1.view(B, -1).max(dim=-1, keepdim=True).values
        max_s2 = sim2.view(B, -1).max(dim=-1, keepdim=True).values
        presence_logit = self.presence_head(
            torch.cat([g_feat, max_hm, mean_hm, max_s1, max_s2, t], dim=-1)
        ).squeeze(-1)

        return hm_logits, pred_xy, presence_logit


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = MicroGrounder().to(device)
    x = torch.randn(2, 3, 288, 448, device=device)
    t = torch.randint(0, VOCAB_SIZE, (2, MAX_TEXT_LEN), device=device)
    hm, xy, pr = m(x, t)
    print(
        f"Params: {count_params(m) / 1e6:.2f}M | hm={tuple(hm.shape)} xy={tuple(xy.shape)} pr={tuple(pr.shape)}"
    )
