"""Giao diện phân loại rác bằng các mô hình đã huấn luyện của ML10."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))
import paths

# VS Code runs this file as a Python script. Streamlit also executes it as
# __main__, but with a script context once the web server is ready.
if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ModuleNotFoundError:
        in_streamlit = False
    else:
        in_streamlit = get_script_run_ctx(suppress_warning=True) is not None

    if not in_streamlit:
        import os
        import subprocess
        import sys

        script = Path(__file__).resolve()
        project_python = PROJECT / ".venv" / "Scripts" / "python.exe"
        python = str(project_python) if project_python.is_file() else sys.executable
        os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "false")
        try:
            exit_code = subprocess.call(
                [python, "-m", "streamlit", "run", str(script),
                 "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                cwd=PROJECT,
            )
        except KeyboardInterrupt:
            exit_code = 0
        raise SystemExit(exit_code)

import streamlit as st
from PIL import Image, ImageOps

from waste_cnn import active_full_run, load_checkpoint, predict_image
from accuracy_model import ImageClassifier, active_accuracy_checkpoint


MODEL_PATH = paths.CNN_MODEL
COURSE_PATH = paths.COURSE_MODELS
CNN_NAME = "EfficientNet-B0"
FULL_PATH = active_full_run(paths.RESULTS / "full_data") / "deployed.pt"
FULL_NAME = "Logistic Regression + EfficientNet-B0 (RealWaste và TrashNet)"
ACCURACY_NAME = "DINOv2 + SigLIP2 (mô hình mở rộng)"
ACCURACY_PATH = active_accuracy_checkpoint(paths.RESULTS) if paths.encoders_present(PROJECT) else None
LABELS = {
    "cardboard": "Bìa carton",
    "food organics": "Rác thực phẩm",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "miscellaneous trash": "Rác hỗn hợp",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "textile trash": "Rác vải",
    "vegetation": "Lá và cành cây",
    "trash": "Rác khác, chưa rõ vật liệu (TrashNet)",
}

BIN_GROUP = {
    "cardboard": "Tái chế", "food organics": "Hữu cơ", "glass": "Tái chế",
    "metal": "Tái chế", "miscellaneous trash": "Rác khác", "paper": "Tái chế",
    "plastic": "Tái chế", "textile trash": "Rác khác", "vegetation": "Hữu cơ",
}


@st.cache_resource
def deployed_model(path, modified_ns):
    # The timestamp refreshes the cached model after training publishes a checkpoint.
    import torch
    torch.set_num_threads(3)
    return load_checkpoint(path)


@st.cache_resource
def course_models(path, modified_ns):
    from course_model import load_classifiers
    return load_classifiers(path)


@st.cache_resource
def accuracy_model(path, modified_ns, material_modified_ns, container_modified_ns):
    return ImageClassifier(PROJECT, path)


def main():
    st.set_page_config(page_title="ML10 · Phân loại rác", layout="centered")
    st.title("Phân loại rác từ ảnh")
    st.caption("Chọn ảnh hoặc chụp một vật rác chính để nhận diện vật liệu.")
    classical = course_models(COURSE_PATH, COURSE_PATH.stat().st_mtime_ns) if COURSE_PATH.is_file() else {}
    neural = {name: path for name, path in [(FULL_NAME, FULL_PATH), (CNN_NAME, MODEL_PATH)] if path.is_file()}
    options = [name for name in (CNN_NAME, FULL_NAME) if name in neural] + list(classical)
    if ACCURACY_PATH is not None:
        options.insert(0, ACCURACY_NAME)
    if not options:
        st.error("Chưa có mô hình. Chạy src/train_cnn.py hoặc src/train_course.py rồi tải lại trang.")
        return
    method = st.selectbox("Mô hình phân loại", options)

    mode = st.radio("Nguồn ảnh", ["Chọn tệp", "Camera"], horizontal=True)
    uploaded = (st.file_uploader("Chọn ảnh rác", type=["jpg", "jpeg", "png", "webp"])
                if mode == "Chọn tệp" else st.camera_input("Chụp ảnh rác"))
    if uploaded is None:
        return
    try:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Không đọc được ảnh này. Hãy chọn một ảnh JPG, PNG hoặc WebP khác.")
        return

    if method == ACCURACY_NAME:
        adapter = ACCURACY_PATH.parent / "material" / "adapter.pt"
        containers = ACCURACY_PATH.parent / "containers" / "adapter.pt"
        model = accuracy_model(ACCURACY_PATH, ACCURACY_PATH.stat().st_mtime_ns,
                               adapter.stat().st_mtime_ns if adapter.is_file() else 0,
                               containers.stat().st_mtime_ns if containers.is_file() else 0)
        labels, threshold = model.labels, model.threshold
        st.caption(f"Bộ nhận diện đang dùng {model.name}.")
        probabilities, preview, overlay = model.predict(image, explain=True)
    elif method in neural:
        path = neural[method]
        model, labels, temperature, threshold = deployed_model(path, path.stat().st_mtime_ns)
        probabilities, preview, overlay = predict_image(model, image, temperature)
    else:
        from course_model import predict_probabilities
        entry = classical[method]
        model, threshold = entry["model"], entry["threshold"]
        labels = model.classes_
        probabilities = predict_probabilities(model, image)
        preview = image.copy()
        preview.thumbnail((640, 480))
        overlay = None
        st.caption(f"{method} dùng màu HSV, cạnh HOG và kết cấu LBP. Các tỷ lệ bên dưới là xác suất do bộ phân loại ước lượng.")
    indices = (-probabilities).argsort(kind="stable")[:3]
    label = labels[indices[0]]
    if label == "trash":
        st.warning("Chưa xác định được vật liệu. Hãy chụp một vật chính trên nền gọn, đủ sáng.")
    elif threshold is None:
        st.warning(f"Chưa chắc chắn. Lớp đứng đầu là {LABELS[label]}. Mô hình này chưa đạt tiêu chí để gợi ý thùng trên tập validation.")
    elif probabilities[indices[0]] < threshold:
        st.warning("Chưa chắc chắn. Với vật có hình in, hãy chụp thêm mép, đường may hoặc mặt sau để thấy rõ chất liệu.")
    else:
        st.subheader(f"Dự đoán: {LABELS[label]}")
        st.write(f"Thùng gợi ý: **{BIN_GROUP[label]}**. Đối chiếu ký hiệu vật liệu và hướng dẫn thu gom tại chỗ.")
    st.markdown("**Ba loại có xác suất cao nhất**")
    for idx in indices:
        p = float(probabilities[idx])
        st.progress(p, text=f"{LABELS[labels[idx]]} · {p:.1%}")
    if method not in neural and method != ACCURACY_NAME:
        st.image(preview, caption="Ảnh đầu vào")
        return
    left, right = st.columns(2)
    left.image(preview, caption="Ảnh đầu vào")
    if overlay is not None:
        source = "Grad-CAM nhánh DINOv2" if method == ACCURACY_NAME else "Grad-CAM"
        right.image(overlay, caption=f"{source} · vùng đỏ đóng góp cho dự đoán {LABELS[label].lower()}")
    else:
        right.caption("Grad-CAM không có vùng đóng góp dương rõ rệt cho ảnh này.")


if __name__ == "__main__":
    main()
