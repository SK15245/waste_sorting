"""Đường dẫn dùng chung của dự án ML10. Mọi script trong src/ và app/ lấy đường dẫn từ đây."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"                                   # hai file ZIP gốc (không đưa lên Git)
REALWASTE_ZIP = RAW / "realwaste.zip"
TRASHNET_ZIP = RAW / "dataset-resized.zip"
MANIFEST = DATA / "manifest.csv"                     # danh sách ảnh, nhóm pHash và tập chia cố định

MODELS = ROOT / "models"
CNN_MODEL = MODELS / "realwaste_cnn.pt"              # checkpoint app dùng
SVM_MODEL = MODELS / "realwaste_svm.joblib"          # baseline đặc trưng thủ công + SVM
COURSE_MODELS = MODELS / "course_classifiers.joblib" # các mô hình theo bài giảng

RESULTS = ROOT / "reports" / "results"               # bảng, hình, log sinh ra khi chạy
EXPERIMENTS = RESULTS / "experiments"
CACHE = ROOT / ".cache"

def checkpoint_file(root, saved_path):
    """Read both the original and the reorganized CNN reference in fusion weights."""
    relative = Path(saved_path)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Invalid CNN reference')
    if relative.parts[0] == 'results':
        relative = Path('reports') / relative
    return root / relative


def encoders_present(root):
    return all((root / '.cache' / name / 'model.safetensors').is_file()
               for name in ('dinov2-base', 'siglip2-base-384'))
