"""
Huấn luyện GPT mini trên văn bản tiếng Việt.

Chạy:  python train.py
       python train.py --du_lieu data/du_lieu.txt --so_buoc 3000
"""
import argparse
import os
import time

import torch

from model import CauHinh, GPTMini
from tokenizer import BoTachTu


def chon_thiet_bi():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # GPU của Mac chip Apple
        return "mps"
    return "cpu"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--du_lieu", nargs="+", default=["data/du_lieu.txt"], help="Một hoặc nhiều file .txt")
    p.add_argument("--thu_muc_luu", default="checkpoints")
    p.add_argument("--so_buoc", type=int, default=1000)
    p.add_argument("--kich_thuoc_lo", type=int, default=32)
    p.add_argument("--do_dai_ngu_canh", type=int, default=128)
    p.add_argument("--toc_do_hoc", type=float, default=1e-3)
    p.add_argument("--so_lop", type=int, default=4)
    p.add_argument("--so_dau", type=int, default=4)
    p.add_argument("--kich_thuoc_an", type=int, default=192)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--danh_gia_moi", type=int, default=50)
    args = p.parse_args()

    torch.manual_seed(42)
    thiet_bi = chon_thiet_bi()
    print(f"Thiết bị: {thiet_bi}")

    # 1. Đọc dữ liệu và tạo bộ tách token
    van_ban = ""
    for duong_dan in args.du_lieu:
        with open(duong_dan, encoding="utf-8") as f:
            van_ban += f.read() + "\n"
    bo_tach = BoTachTu.tu_van_ban(van_ban)
    du_lieu = torch.tensor(bo_tach.ma_hoa(van_ban), dtype=torch.long)
    print(f"Số ký tự trong dữ liệu: {len(du_lieu):,} | Kích thước từ vựng: {bo_tach.kich_thuoc}")

    # Chia xen kẽ theo dòng: cứ 10 dòng thì 1 dòng dùng để kiểm tra, 9 dòng để huấn luyện.
    # (Nếu cắt 10% cuối file, tập kiểm tra sẽ chỉ toàn một chủ đề -> đánh giá sai lệch.)
    cac_dong = van_ban.splitlines(keepends=True)
    tap_huan_luyen = torch.tensor(bo_tach.ma_hoa("".join(d for i, d in enumerate(cac_dong) if i % 10 != 9)))
    tap_kiem_tra = torch.tensor(bo_tach.ma_hoa("".join(d for i, d in enumerate(cac_dong) if i % 10 == 9)))

    def lay_lo(tach):
        d = tap_huan_luyen if tach == "train" else tap_kiem_tra
        ix = torch.randint(len(d) - args.do_dai_ngu_canh - 1, (args.kich_thuoc_lo,))
        x = torch.stack([d[i:i + args.do_dai_ngu_canh] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + args.do_dai_ngu_canh] for i in ix])
        return x.to(thiet_bi), y.to(thiet_bi)

    # 2. Tạo mô hình
    ch = CauHinh(
        kich_thuoc_tu_vung=bo_tach.kich_thuoc,
        do_dai_ngu_canh=args.do_dai_ngu_canh,
        so_lop=args.so_lop,
        so_dau=args.so_dau,
        kich_thuoc_an=args.kich_thuoc_an,
        dropout=args.dropout,
    )
    mo_hinh = GPTMini(ch).to(thiet_bi)
    print(f"Số tham số: {mo_hinh.so_tham_so() / 1e6:.2f} triệu")

    toi_uu = torch.optim.AdamW(mo_hinh.parameters(), lr=args.toc_do_hoc, weight_decay=0.1)
    lich_lr = torch.optim.lr_scheduler.CosineAnnealingLR(toi_uu, T_max=args.so_buoc, eta_min=args.toc_do_hoc / 10)

    @torch.no_grad()
    def uoc_luong_loss(so_lan=20):
        mo_hinh.eval()
        kq = {}
        for tach in ("train", "val"):
            losses = torch.zeros(so_lan)
            for k in range(so_lan):
                x, y = lay_lo(tach)
                _, loss = mo_hinh(x, y)
                losses[k] = loss.item()
            kq[tach] = losses.mean().item()
        mo_hinh.train()
        return kq

    # 3. Vòng lặp huấn luyện
    os.makedirs(args.thu_muc_luu, exist_ok=True)
    bat_dau = time.time()
    loss_tot_nhat = float("inf")
    duong_dan_ckpt = os.path.join(args.thu_muc_luu, "mo_hinh.pt")
    bo_tach.luu(os.path.join(args.thu_muc_luu, "tu_vung.json"))
    for buoc in range(args.so_buoc + 1):
        if buoc % args.danh_gia_moi == 0:
            l = uoc_luong_loss()
            ghi_chu = ""
            # Chỉ lưu khi loss kiểm tra giảm -> tránh lưu mô hình đã "học thuộc lòng" (overfit)
            if l["val"] < loss_tot_nhat:
                loss_tot_nhat = l["val"]
                torch.save({"cau_hinh": ch.__dict__, "trong_so": mo_hinh.state_dict()}, duong_dan_ckpt)
                ghi_chu = "  <- đã lưu"
            print(f"Bước {buoc:5d} | loss huấn luyện {l['train']:.4f} | loss kiểm tra {l['val']:.4f} "
                  f"| {time.time() - bat_dau:.0f}s{ghi_chu}")

        x, y = lay_lo("train")
        _, loss = mo_hinh(x, y)
        toi_uu.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mo_hinh.parameters(), 1.0)
        toi_uu.step()
        lich_lr.step()

    # 4. Nạp lại mô hình tốt nhất
    mo_hinh.load_state_dict(torch.load(duong_dan_ckpt, map_location=thiet_bi)["trong_so"])
    print(f"Mô hình tốt nhất (loss kiểm tra {loss_tot_nhat:.4f}) nằm ở '{duong_dan_ckpt}'")

    # 5. Thử sinh văn bản
    mo_hinh.eval()
    dau_vao = torch.tensor([bo_tach.ma_hoa("Việt Nam")], device=thiet_bi)
    ra = mo_hinh.sinh_van_ban(dau_vao, 200, nhiet_do=0.8, top_k=20)
    print("\n--- Mẫu sinh thử ---")
    print(bo_tach.giai_ma(ra[0].tolist()))


if __name__ == "__main__":
    main()
