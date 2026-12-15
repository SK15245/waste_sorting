# Dữ liệu ML10

Thư mục này không chứa ảnh. Hai file ZIP gốc được đặt trong `data/raw/`. Thư mục `data/raw/` nằm trong `.gitignore` nên không được đưa lên Git.

| Bộ | Nguồn | File | Số ảnh | Giấy phép | SHA-256 |
|---|---|---|---:|---|---|
| RealWaste | [UCI ID 908](https://archive.ics.uci.edu/dataset/908/realwaste), DOI 10.24432/C5SS4G | `realwaste.zip` (689 MB) | 4.752 | CC BY 4.0 | `1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3` |
| TrashNet | [Hugging Face `garythung/trashnet`](https://huggingface.co/datasets/garythung/trashnet) | `dataset-resized.zip` (43 MB) | 2.527 | MIT | `c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c` |

## Tải hoặc kiểm tra

Chạy từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe .\data\download_data.py
```

Script tải file còn thiếu vào `data/raw/`. Với file đã có, script kiểm tra SHA-256 để chắc chắn đúng phiên bản dùng trong thí nghiệm. Nếu đã tải bằng trình duyệt, chép file vào `data/raw/` và đổi tên đúng như bảng trên, ví dụ đổi `dataset-resized (1).zip` thành `dataset-resized.zip`. Không cần giải nén, vì các script đọc ảnh trực tiếp từ ZIP.

## `manifest.csv`

Đây là tập chia cố định, dùng cho mọi thí nghiệm. File được tạo bởi `src/baseline.py`. Mỗi dòng ứng với một ảnh.

| Cột | Ý nghĩa |
|---|---|
| `domain` | `RealWaste` hoặc `TrashNet` |
| `path` | Đường dẫn ảnh bên trong file ZIP |
| `label` | Nhãn lớp, viết thường |
| `width`, `height` | Kích thước gốc, tính bằng pixel |
| `brightness`, `red`, `green`, `blue` | Độ sáng và màu trung bình, thang 0–255 |
| `phash` | Perceptual hash 64 bit |
| `group` | Nhóm ảnh gần trùng. Hai ảnh có pHash cách nhau ≤ 5 bit thuộc cùng một nhóm |
| `split` | `train` / `validation` / `test`. Tỷ lệ 70/15/15, chia theo nhóm, phân tầng theo bộ và lớp, seed 42 |

Phân tích chi tiết nằm trong [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb).
