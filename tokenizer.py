"""
Bộ tách token mức ký tự cho tiếng Việt.

Văn bản được chuẩn hoá Unicode NFC để mỗi chữ có dấu (vd: "ế", "ữ")
là MỘT ký tự duy nhất, thay vì chữ cái + dấu tổ hợp rời nhau.
"""
import json
import unicodedata


def chuan_hoa(van_ban: str) -> str:
    return unicodedata.normalize("NFC", van_ban)


class BoTachTu:
    def __init__(self, cac_ky_tu):
        self.cac_ky_tu = list(cac_ky_tu)
        self.stoi = {c: i for i, c in enumerate(self.cac_ky_tu)}
        self.itos = {i: c for i, c in enumerate(self.cac_ky_tu)}

    @classmethod
    def tu_van_ban(cls, van_ban: str):
        return cls(sorted(set(chuan_hoa(van_ban))))

    @property
    def kich_thuoc(self):
        return len(self.cac_ky_tu)

    def ma_hoa(self, van_ban: str):
        # Bỏ qua ký tự lạ không có trong từ vựng
        return [self.stoi[c] for c in chuan_hoa(van_ban) if c in self.stoi]

    def giai_ma(self, ids):
        return "".join(self.itos[i] for i in ids)

    def luu(self, duong_dan):
        with open(duong_dan, "w", encoding="utf-8") as f:
            json.dump(self.cac_ky_tu, f, ensure_ascii=False)

    @classmethod
    def tai(cls, duong_dan):
        with open(duong_dan, encoding="utf-8") as f:
            return cls(json.load(f))
