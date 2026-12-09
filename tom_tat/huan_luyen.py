"""
Tinh chỉnh (fine-tune) mô hình ViT5 để TÓM TẮT văn bản tiếng Việt.

Mô hình gốc : VietAI/vit5-base (T5 huấn luyện sẵn trên tiếng Việt, ~226 triệu tham số)
Dữ liệu      : VietNews (bài báo + đoạn tóm tắt), hoặc file riêng của bạn (.csv / .jsonl)

Chạy thử nhanh : python tom_tat/huan_luyen.py --so_mau_huan_luyen 200 --so_mau_kiem_tra 20
Huấn luyện     : python tom_tat/huan_luyen.py --so_mau_huan_luyen 10000 --so_epoch 1
Dữ liệu riêng  : python tom_tat/huan_luyen.py --du_lieu du_lieu_cua_toi.csv \
                     --cot_van_ban van_ban --cot_tom_tat tom_tat
"""
import argparse
import math
import os
import random
import sys
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import chon_thiet_bi, lam_sach, tinh_rouge, tom_tat_lo  # noqa: E402


def doc_du_lieu(args):
    """Trả về (tập huấn luyện, tập kiểm tra), mỗi tập là list các cặp (văn bản, tóm tắt)."""
    if os.path.isfile(args.du_lieu):
        loai = "csv" if args.du_lieu.endswith(".csv") else "json"
        ds = load_dataset(loai, data_files=args.du_lieu)["train"].shuffle(seed=42)
        so_kt = max(1, min(args.so_mau_kiem_tra, len(ds) // 10))
        ds = ds.train_test_split(test_size=so_kt, seed=42)
        train, val = ds["train"], ds["test"]
    else:
        train = load_dataset(args.du_lieu, split="train")
        val = load_dataset(args.du_lieu, split="validation")

    def lay(ds, n):
        n = min(n, len(ds))
        ds = ds.shuffle(seed=42).select(range(n))
        return [(lam_sach(a), lam_sach(b)) for a, b in zip(ds[args.cot_van_ban], ds[args.cot_tom_tat])
                if a and b]

    return lay(train, args.so_mau_huan_luyen), lay(val, args.so_mau_kiem_tra)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mo_hinh", default="VietAI/vit5-base")
    p.add_argument("--du_lieu", default="Yuhthe/vietnews", help="Tên dataset Hugging Face hoặc đường dẫn .csv/.jsonl")
    p.add_argument("--cot_van_ban", default="article")
    p.add_argument("--cot_tom_tat", default="abstract")
    p.add_argument("--thu_muc_luu", default="tom_tat/mo_hinh_tom_tat")
    p.add_argument("--so_mau_huan_luyen", type=int, default=5000)
    p.add_argument("--so_mau_kiem_tra", type=int, default=100)
    p.add_argument("--so_epoch", type=int, default=1)
    p.add_argument("--kich_thuoc_lo", type=int, default=4)
    p.add_argument("--tich_luy_gradient", type=int, default=4, help="Lô hiệu dụng = kich_thuoc_lo x số này")
    p.add_argument("--toc_do_hoc", type=float, default=3e-4)
    p.add_argument("--do_dai_vao", type=int, default=512, help="Số token tối đa của văn bản gốc")
    p.add_argument("--do_dai_ra", type=int, default=128, help="Số token tối đa của bản tóm tắt")
    p.add_argument("--danh_gia_moi", type=int, default=100, help="Đánh giá sau mỗi N bước cập nhật")
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    thiet_bi = chon_thiet_bi()
    # bf16 giúp nhanh hơn và tốn ít bộ nhớ hơn trên GPU mới (A100, L4).
    # GPU T4 không hỗ trợ bf16 -> chạy fp32 (không dùng fp16 vì T5 hay bị tràn số -> loss = nan).
    dung_bf16 = thiet_bi == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Thiết bị: {thiet_bi}" + (f" ({torch.cuda.get_device_name()})" if thiet_bi == "cuda" else "")
          + (" | bf16" if dung_bf16 else " | fp32"))

    # 1. Dữ liệu
    tap_train, tap_val = doc_du_lieu(args)
    print(f"Số mẫu huấn luyện: {len(tap_train):,} | kiểm tra: {len(tap_val):,}")

    # 2. Mô hình + tokenizer đã huấn luyện sẵn
    tokenizer = AutoTokenizer.from_pretrained(args.mo_hinh)
    mo_hinh = AutoModelForSeq2SeqLM.from_pretrained(args.mo_hinh).to(thiet_bi)
    print(f"Số tham số: {sum(p.numel() for p in mo_hinh.parameters()) / 1e6:.0f} triệu")

    def tao_lo(cac_cap):
        van_ban, tom_tat = zip(*cac_cap)
        x = tokenizer(list(van_ban), max_length=args.do_dai_vao, truncation=True, padding=True, return_tensors="pt")
        y = tokenizer(list(tom_tat), max_length=args.do_dai_ra, truncation=True, padding=True, return_tensors="pt")
        nhan = y.input_ids.masked_fill(y.input_ids == tokenizer.pad_token_id, -100)  # bỏ qua padding khi tính loss
        return x.input_ids.to(thiet_bi), x.attention_mask.to(thiet_bi), nhan.to(thiet_bi)

    @torch.no_grad()
    def loss_kiem_tra():
        mo_hinh.eval()
        tong, n = 0.0, 0
        for i in range(0, len(tap_val), args.kich_thuoc_lo):
            ids, mask, nhan = tao_lo(tap_val[i:i + args.kich_thuoc_lo])
            tong += mo_hinh(input_ids=ids, attention_mask=mask, labels=nhan).loss.item()
            n += 1
        mo_hinh.train()
        return tong / max(n, 1)

    # 3. Tối ưu
    so_lo_moi_epoch = math.ceil(len(tap_train) / args.kich_thuoc_lo)
    tong_buoc = math.ceil(so_lo_moi_epoch / args.tich_luy_gradient) * args.so_epoch
    toi_uu = torch.optim.AdamW(mo_hinh.parameters(), lr=args.toc_do_hoc, weight_decay=0.01)
    lich_lr = get_linear_schedule_with_warmup(toi_uu, int(0.05 * tong_buoc), tong_buoc)
    print(f"Tổng số bước cập nhật: {tong_buoc}")

    l = loss_kiem_tra()
    print(f"Trước khi huấn luyện | loss kiểm tra {l:.4f}")
    loss_tot_nhat = float("inf")
    os.makedirs(args.thu_muc_luu, exist_ok=True)

    def luu_neu_tot(buoc):
        nonlocal loss_tot_nhat
        l = loss_kiem_tra()
        ghi_chu = ""
        if l < loss_tot_nhat:
            loss_tot_nhat = l
            mo_hinh.save_pretrained(args.thu_muc_luu)
            tokenizer.save_pretrained(args.thu_muc_luu)
            ghi_chu = "  <- đã lưu"
        print(f"Bước {buoc:5d}/{tong_buoc} | loss kiểm tra {l:.4f}{ghi_chu}", flush=True)

    # 4. Vòng lặp huấn luyện
    mo_hinh.train()
    buoc, bat_dau, loss_cong_don = 0, time.time(), 0.0
    for epoch in range(args.so_epoch):
        random.shuffle(tap_train)
        # Gom các bài có độ dài gần nhau vào cùng lô -> ít padding, chạy nhanh hơn
        khoi = [tap_train[i:i + args.kich_thuoc_lo * 50] for i in range(0, len(tap_train), args.kich_thuoc_lo * 50)]
        cac_lo = []
        for k in khoi:
            k = sorted(k, key=lambda c: len(c[0]))
            cac_lo += [k[i:i + args.kich_thuoc_lo] for i in range(0, len(k), args.kich_thuoc_lo)]
        random.shuffle(cac_lo)

        for j, lo in enumerate(cac_lo):
            ids, mask, nhan = tao_lo(lo)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dung_bf16):
                loss = mo_hinh(input_ids=ids, attention_mask=mask, labels=nhan).loss / args.tich_luy_gradient
            loss.backward()
            loss_cong_don += loss.item()

            if (j + 1) % args.tich_luy_gradient == 0 or j == len(cac_lo) - 1:
                torch.nn.utils.clip_grad_norm_(mo_hinh.parameters(), 1.0)
                toi_uu.step()
                lich_lr.step()
                toi_uu.zero_grad(set_to_none=True)
                buoc += 1
                if buoc % 10 == 0:
                    da_chay = time.time() - bat_dau
                    con_lai = da_chay / buoc * (tong_buoc - buoc)
                    print(f"Epoch {epoch + 1} | bước {buoc}/{tong_buoc} | loss {loss_cong_don / 10:.4f} "
                          f"| đã chạy {da_chay / 60:.1f} phút, còn ~{con_lai / 60:.1f} phút", flush=True)
                    loss_cong_don = 0.0
                if buoc % args.danh_gia_moi == 0:
                    luu_neu_tot(buoc)
    if buoc % args.danh_gia_moi != 0:
        luu_neu_tot(buoc)

    # 5. Đánh giá ROUGE với mô hình tốt nhất
    mo_hinh = AutoModelForSeq2SeqLM.from_pretrained(args.thu_muc_luu).to(thiet_bi).eval()
    du_doan = []
    for i in range(0, len(tap_val), 8):
        du_doan += tom_tat_lo(mo_hinh, tokenizer, [v for v, _ in tap_val[i:i + 8]], thiet_bi,
                              args.do_dai_vao, args.do_dai_ra)
    print("\nROUGE trên tập kiểm tra:", tinh_rouge(du_doan, [t for _, t in tap_val]))
    print("\n--- Ví dụ ---")
    print("VĂN BẢN   :", tap_val[0][0][:400], "...")
    print("THAM CHIẾU:", tap_val[0][1])
    print("MÔ HÌNH   :", du_doan[0])
    print(f"\nĐã lưu mô hình vào '{args.thu_muc_luu}/'")


if __name__ == "__main__":
    main()
