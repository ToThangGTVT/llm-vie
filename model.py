"""
Mô hình ngôn ngữ GPT mini (Transformer chỉ có decoder), viết từ đầu bằng PyTorch.

Các thành phần chính:
  - Token embedding + position embedding
  - N khối Transformer (Multi-Head Self-Attention có mask nhân quả + MLP)
  - LayerNorm cuối và lớp tuyến tính ra xác suất ký tự tiếp theo
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CauHinh:
    kich_thuoc_tu_vung: int = 128   # số ký tự khác nhau (vocab size)
    do_dai_ngu_canh: int = 128      # số token tối đa mô hình nhìn thấy (block size)
    so_lop: int = 4                 # số khối Transformer
    so_dau: int = 4                 # số đầu attention
    kich_thuoc_an: int = 192        # chiều embedding
    dropout: float = 0.1


class TuChuYNhanQua(nn.Module):
    """Multi-head self-attention có mask nhân quả: token chỉ nhìn được quá khứ."""

    def __init__(self, ch: CauHinh):
        super().__init__()
        assert ch.kich_thuoc_an % ch.so_dau == 0
        self.so_dau = ch.so_dau
        self.qkv = nn.Linear(ch.kich_thuoc_an, 3 * ch.kich_thuoc_an)
        self.chieu_ra = nn.Linear(ch.kich_thuoc_an, ch.kich_thuoc_an)
        self.dropout = nn.Dropout(ch.dropout)
        self.p_dropout = ch.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, so_dau, T, C // so_dau)
        q = q.view(B, T, self.so_dau, C // self.so_dau).transpose(1, 2)
        k = k.view(B, T, self.so_dau, C // self.so_dau).transpose(1, 2)
        v = v.view(B, T, self.so_dau, C // self.so_dau).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.p_dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.chieu_ra(y))


class MLP(nn.Module):
    def __init__(self, ch: CauHinh):
        super().__init__()
        self.mang = nn.Sequential(
            nn.Linear(ch.kich_thuoc_an, 4 * ch.kich_thuoc_an),
            nn.GELU(),
            nn.Linear(4 * ch.kich_thuoc_an, ch.kich_thuoc_an),
            nn.Dropout(ch.dropout),
        )

    def forward(self, x):
        return self.mang(x)


class KhoiTransformer(nn.Module):
    def __init__(self, ch: CauHinh):
        super().__init__()
        self.ln1 = nn.LayerNorm(ch.kich_thuoc_an)
        self.attn = TuChuYNhanQua(ch)
        self.ln2 = nn.LayerNorm(ch.kich_thuoc_an)
        self.mlp = MLP(ch)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # kết nối tắt (residual)
        x = x + self.mlp(self.ln2(x))
        return x


class GPTMini(nn.Module):
    def __init__(self, ch: CauHinh):
        super().__init__()
        self.ch = ch
        self.nhung_token = nn.Embedding(ch.kich_thuoc_tu_vung, ch.kich_thuoc_an)
        self.nhung_vi_tri = nn.Embedding(ch.do_dai_ngu_canh, ch.kich_thuoc_an)
        self.drop = nn.Dropout(ch.dropout)
        self.cac_khoi = nn.ModuleList([KhoiTransformer(ch) for _ in range(ch.so_lop)])
        self.ln_cuoi = nn.LayerNorm(ch.kich_thuoc_an)
        self.dau_ra = nn.Linear(ch.kich_thuoc_an, ch.kich_thuoc_tu_vung, bias=False)
        self.dau_ra.weight = self.nhung_token.weight  # chia sẻ trọng số (weight tying)
        self.apply(self._khoi_tao)

    @staticmethod
    def _khoi_tao(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def so_tham_so(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, muc_tieu=None):
        B, T = idx.shape
        vi_tri = torch.arange(T, device=idx.device)
        x = self.drop(self.nhung_token(idx) + self.nhung_vi_tri(vi_tri))
        for khoi in self.cac_khoi:
            x = khoi(x)
        logits = self.dau_ra(self.ln_cuoi(x))

        loss = None
        if muc_tieu is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), muc_tieu.view(-1))
        return logits, loss

    @torch.no_grad()
    def sinh_van_ban(self, idx, so_token_moi, nhiet_do=0.8, top_k=None):
        """Sinh tiếp `so_token_moi` token từ chuỗi đầu vào idx (B, T)."""
        for _ in range(so_token_moi):
            idx_cat = idx[:, -self.ch.do_dai_ngu_canh:]
            logits, _ = self(idx_cat)
            logits = logits[:, -1, :] / max(nhiet_do, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -math.inf
            xac_suat = F.softmax(logits, dim=-1)
            tiep_theo = torch.multinomial(xac_suat, num_samples=1)
            idx = torch.cat([idx, tiep_theo], dim=1)
        return idx
