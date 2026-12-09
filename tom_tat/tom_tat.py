"""
Dùng mô hình đã huấn luyện để tóm tắt văn bản tiếng Việt.

Chạy:  python tom_tat/tom_tat.py --file bai_bao.txt
       python tom_tat/tom_tat.py --van_ban "Nội dung cần tóm tắt ..."
       python tom_tat/tom_tat.py          (chế độ tương tác: dán văn bản, Enter 2 lần để tóm tắt)
"""
import argparse
import os
import sys

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import chon_thiet_bi, tom_tat_lo  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mo_hinh", default="tom_tat/mo_hinh_tom_tat")
    p.add_argument("--van_ban", default=None)
    p.add_argument("--file", default=None)
    p.add_argument("--do_dai_ra", type=int, default=128)
    p.add_argument("--so_beam", type=int, default=4)
    args = p.parse_args()

    thiet_bi = chon_thiet_bi()
    tokenizer = AutoTokenizer.from_pretrained(args.mo_hinh)
    mo_hinh = AutoModelForSeq2SeqLM.from_pretrained(args.mo_hinh).to(thiet_bi).eval()

    def chay(vb):
        return tom_tat_lo(mo_hinh, tokenizer, [vb], thiet_bi, do_dai_ra=args.do_dai_ra, so_beam=args.so_beam)[0]

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            print(chay(f.read()))
        return
    if args.van_ban:
        print(chay(args.van_ban))
        return

    print("Dán văn bản cần tóm tắt, nhấn Enter 2 lần để tóm tắt. Ctrl+C để thoát.")
    while True:
        try:
            dong = []
            while True:
                d = input()
                if not d.strip():
                    break
                dong.append(d)
        except (EOFError, KeyboardInterrupt):
            break
        if dong:
            print("\n>>> TÓM TẮT:", chay("\n".join(dong)), "\n")


if __name__ == "__main__":
    main()
