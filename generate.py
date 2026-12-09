"""
Sinh văn bản từ mô hình đã huấn luyện.

Chạy:  python generate.py --cau_mo_dau "Công cha"
       python generate.py            (chế độ trò chuyện tương tác)
"""
import argparse

import torch

from model import CauHinh, GPTMini
from tokenizer import BoTachTu
from train import chon_thiet_bi


def tai_mo_hinh(thu_muc, thiet_bi):
    ckpt = torch.load(f"{thu_muc}/mo_hinh.pt", map_location=thiet_bi)
    mo_hinh = GPTMini(CauHinh(**ckpt["cau_hinh"])).to(thiet_bi)
    mo_hinh.load_state_dict(ckpt["trong_so"])
    mo_hinh.eval()
    return mo_hinh, BoTachTu.tai(f"{thu_muc}/tu_vung.json")


def sinh(mo_hinh, bo_tach, cau, so_ky_tu, nhiet_do, top_k, thiet_bi):
    ids = bo_tach.ma_hoa(cau) or [bo_tach.stoi.get("\n", 0)]
    x = torch.tensor([ids], device=thiet_bi)
    ra = mo_hinh.sinh_van_ban(x, so_ky_tu, nhiet_do=nhiet_do, top_k=top_k)
    return bo_tach.giai_ma(ra[0].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--thu_muc", default="checkpoints")
    p.add_argument("--cau_mo_dau", default=None)
    p.add_argument("--so_ky_tu", type=int, default=300)
    p.add_argument("--nhiet_do", type=float, default=0.8, help="Cao = sáng tạo hơn, thấp = an toàn hơn")
    p.add_argument("--top_k", type=int, default=20)
    args = p.parse_args()

    thiet_bi = chon_thiet_bi()
    mo_hinh, bo_tach = tai_mo_hinh(args.thu_muc, thiet_bi)

    if args.cau_mo_dau is not None:
        print(sinh(mo_hinh, bo_tach, args.cau_mo_dau, args.so_ky_tu, args.nhiet_do, args.top_k, thiet_bi))
        return

    print("Nhập câu mở đầu để mô hình viết tiếp (gõ 'thoat' để thoát).")
    while True:
        try:
            cau = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if cau.lower() in ("thoat", "thoát", "exit", "quit"):
            break
        print("Mô hình:", sinh(mo_hinh, bo_tach, cau, args.so_ky_tu, args.nhiet_do, args.top_k, thiet_bi))


if __name__ == "__main__":
    main()
