"""
Tải văn bản tiếng Việt từ Wikipedia (giấy phép CC BY-SA) để có thêm dữ liệu huấn luyện.

Chạy:  python tai_du_lieu.py                      (mặc định ~1.5 triệu ký tự)
       python tai_du_lieu.py --so_ky_tu 3000000
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request

API = "https://vi.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gpt-mini-tieng-viet/1.0 (educational demo)"}

# Các bài "trung tâm": lấy danh sách liên kết từ những bài này để có bài viết chất lượng
BAI_GOC = ["Việt Nam", "Lịch sử Việt Nam", "Văn hóa Việt Nam", "Hà Nội", "Thành phố Hồ Chí Minh",
           "Ẩm thực Việt Nam", "Văn học Việt Nam", "Địa lý Việt Nam", "Tiếng Việt", "Huế"]


def goi_api(**tham_so):
    tham_so.update(format="json", formatversion="2")
    url = API + "?" + urllib.parse.urlencode(tham_so)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def lay_lien_ket(tieu_de):
    kq = goi_api(action="query", prop="links", titles=tieu_de, plnamespace=0, pllimit="max")
    trang = kq["query"]["pages"][0]
    return [l["title"] for l in trang.get("links", [])]


def lay_noi_dung(tieu_de):
    kq = goi_api(action="query", prop="extracts", explaintext=1, titles=tieu_de, redirects=1)
    return kq["query"]["pages"][0].get("extract", "")


def lam_sach(van_ban):
    van_ban = re.sub(r"\n=+ .*? =+\n", "\n", van_ban)      # bỏ tiêu đề mục "== ... =="
    van_ban = re.sub(r"\n{2,}", "\n", van_ban)
    return van_ban.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--so_ky_tu", type=int, default=1_500_000)
    p.add_argument("--dau_ra", default="data/wikipedia.txt")
    args = p.parse_args()

    tieu_de_list = list(BAI_GOC)
    for bai in BAI_GOC:
        try:
            tieu_de_list += lay_lien_ket(bai)
        except Exception as e:
            print(f"Lỗi lấy liên kết '{bai}': {e}")
    tieu_de_list = list(dict.fromkeys(tieu_de_list))  # bỏ trùng, giữ thứ tự
    print(f"Tìm thấy {len(tieu_de_list)} bài viết")

    tong = 0
    with open(args.dau_ra, "w", encoding="utf-8") as f:
        for i, td in enumerate(tieu_de_list):
            if tong >= args.so_ky_tu:
                break
            try:
                nd = lam_sach(lay_noi_dung(td))
            except Exception as e:
                print(f"Bỏ qua '{td}': {e}")
                continue
            if len(nd) < 500:
                continue
            f.write(nd + "\n")
            tong += len(nd)
            print(f"[{i + 1}] {td}: {len(nd):,} ký tự | tổng {tong:,}")
            time.sleep(0.1)  # lịch sự với máy chủ Wikipedia
    print(f"Xong! Đã ghi {tong:,} ký tự vào {args.dau_ra}")


if __name__ == "__main__":
    main()
