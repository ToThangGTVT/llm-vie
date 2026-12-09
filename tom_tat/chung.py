"""Các hàm dùng chung cho huấn luyện và chạy mô hình tóm tắt."""
import re

import torch
from rouge_score import rouge_scorer


def chon_thiet_bi():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # GPU của Mac chip Apple
        return "mps"
    return "cpu"


def lam_sach(van_ban: str) -> str:
    """Dữ liệu VietNews có dấu cách thừa trước dấu câu ("Hà Nội , ngày ...") -> sửa lại."""
    van_ban = van_ban.replace("_", " ")
    van_ban = re.sub(r"\s+([,.;:!?%)\]”])", r"\1", van_ban)
    van_ban = re.sub(r"([(\[“])\s+", r"\1", van_ban)
    van_ban = re.sub(r'"\s*(.*?)\s*"', r'"\1"', van_ban)  # " abc " -> "abc"
    return re.sub(r"\s+", " ", van_ban).strip()


class _TachTuTiengViet:
    """Bộ tách từ cho ROUGE. Bộ mặc định của rouge_score xoá mọi chữ không phải a-z,
    tức là xoá hết chữ có dấu tiếng Việt -> điểm sai. Ở đây giữ nguyên chữ Unicode."""

    def tokenize(self, text):
        return re.findall(r"\w+", text.lower())


def tinh_rouge(du_doan, tham_chieu):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=_TachTuTiengViet())
    tong = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for d, t in zip(du_doan, tham_chieu):
        kq = scorer.score(t, d)
        for k in tong:
            tong[k] += kq[k].fmeasure
    return {k: round(100 * v / max(len(du_doan), 1), 2) for k, v in tong.items()}


@torch.no_grad()
def tom_tat_lo(mo_hinh, tokenizer, cac_van_ban, thiet_bi, do_dai_vao=512, do_dai_ra=128, so_beam=4):
    dau_vao = tokenizer([lam_sach(v) for v in cac_van_ban], max_length=do_dai_vao, truncation=True,
                        padding=True, return_tensors="pt").to(thiet_bi)
    ra = mo_hinh.generate(**dau_vao, max_new_tokens=do_dai_ra, num_beams=so_beam,
                          no_repeat_ngram_size=3, early_stopping=True)
    return tokenizer.batch_decode(ra, skip_special_tokens=True)
