# llm-vie

Các mô hình AI ngôn ngữ tiếng Việt đơn giản.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. GPT Mini tiếng Việt

Một mô hình ngôn ngữ (LLM) nhỏ viết từ đầu bằng PyTorch. Kiến trúc giống GPT (Transformer chỉ có decoder), tách token theo từng ký tự, chạy được trên Mac (GPU MPS), GPU NVIDIA hoặc CPU.

### Cấu trúc

| File | Nội dung |
|---|---|
| `model.py` | Mô hình GPT: embedding, self-attention nhân quả, MLP, sinh văn bản |
| `tokenizer.py` | Bộ tách token mức ký tự (chuẩn hoá Unicode NFC cho chữ có dấu) |
| `train.py` | Huấn luyện, tự lưu checkpoint có loss kiểm tra thấp nhất |
| `generate.py` | Sinh văn bản / trò chuyện tương tác |
| `tai_du_lieu.py` | Tải thêm văn bản tiếng Việt từ Wikipedia |
| `data/du_lieu.txt` | Dữ liệu mẫu nhỏ (ca dao, tục ngữ, văn miêu tả, truyện) |

### Cách dùng

```bash
source .venv/bin/activate          # môi trường đã cài sẵn torch

# 1. (Nên làm) tải thêm dữ liệu, mặc định ~1,5 triệu ký tự
python tai_du_lieu.py

# 2. Huấn luyện
python train.py --du_lieu data/du_lieu.txt data/wikipedia.txt --so_buoc 5000

# 3. Sinh văn bản
python generate.py --cau_mo_dau "Việt Nam là"
python generate.py                 # chế độ tương tác
```

Các tham số chính của `train.py`: `--so_lop`, `--so_dau`, `--kich_thuoc_an` (độ lớn mô hình), `--do_dai_ngu_canh`, `--so_buoc`, `--toc_do_hoc`, `--dropout`.
Tham số của `generate.py`: `--nhiet_do` (cao thì sáng tạo hơn, thấp thì an toàn hơn), `--top_k`, `--so_ky_tu`.

### Lưu ý

- Đây là mô hình **dự đoán ký tự tiếp theo**, không phải chatbot trả lời câu hỏi. Nó viết tiếp văn bản theo phong cách của dữ liệu đã học.
- Chất lượng phụ thuộc chủ yếu vào **lượng dữ liệu**. Chỉ dùng `data/du_lieu.txt` (~8 nghìn ký tự) thì mô hình chỉ học được vài chữ rồi bắt đầu học thuộc lòng. Có từ 1 triệu ký tự trở lên thì mới viết ra được câu tiếng Việt khá đúng chính tả.
- Muốn mô hình viết theo phong cách riêng, hãy thêm file `.txt` của bạn vào `--du_lieu`.

---

## 2. Mô hình tóm tắt văn bản tiếng Việt (`tom_tat/`)

Tinh chỉnh `VietAI/vit5-base` trên bộ dữ liệu VietNews (`Yuhthe/vietnews`).

| File | Nội dung |
|---|---|
| `tom_tat/huan_luyen_tom_tat_colab.ipynb` | **Notebook cho Google Colab**: mở trên Colab, chọn GPU rồi chạy từ trên xuống |
| `tom_tat/huan_luyen.py` | Script huấn luyện (tự lưu bản tốt nhất, tính ROUGE) |
| `tom_tat/tom_tat.py` | Tóm tắt văn bản bằng mô hình đã huấn luyện |
| `tom_tat/chung.py` | Hàm dùng chung (làm sạch văn bản, ROUGE tiếng Việt, sinh tóm tắt) |

Dữ liệu riêng: file `.csv` hoặc `.jsonl` có 2 cột, ví dụ `van_ban` và `tom_tat`:
```bash
python tom_tat/huan_luyen.py --du_lieu cua_toi.csv --cot_van_ban van_ban --cot_tom_tat tom_tat
```
Lưu ý: cần `transformers` bản 4.x (`pip install "transformers>=4.45,<5"`), vì bản 5.x đọc sai tokenizer của ViT5.
