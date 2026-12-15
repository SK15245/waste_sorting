"""Giao diện phân loại rác bằng mô hình học chuyển giao của ML10."""
from pathlib import Path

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
        project_python = script.parents[1] / ".venv" / "Scripts" / "python.exe"
        python = str(project_python) if project_python.is_file() else sys.executable
        os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "false")
        try:
            exit_code = subprocess.call(
                [python, "-m", "streamlit", "run", str(script),
                 "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                cwd=script.parents[1],
            )
        except KeyboardInterrupt:
            exit_code = 0
        raise SystemExit(exit_code)

import streamlit as st
from PIL import Image, ImageOps

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import CNN_MODEL, COURSE_MODELS  # noqa: E402
from waste_cnn import load_checkpoint, predict_image  # noqa: E402


MODEL_PATH = CNN_MODEL
COURSE_PATH = COURSE_MODELS
CNN_NAME = "EfficientNet-B0"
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
}

BIN_GROUP = {
    "cardboard": "Tái chế", "food organics": "Hữu cơ", "glass": "Tái chế",
    "metal": "Tái chế", "miscellaneous trash": "Rác khác", "paper": "Tái chế",
    "plastic": "Tái chế", "textile trash": "Rác khác", "vegetation": "Hữu cơ",
}


@st.cache_resource
def deployed_model(path, modified_ns):
    # The timestamp refreshes the cached model after training publishes a checkpoint.
    return load_checkpoint(path)


@st.cache_resource
def course_models(path, modified_ns):
    import joblib
    return joblib.load(path)


def main():
    st.set_page_config(page_title="ML10 · Phân loại rác", layout="centered")
    st.title("Phân loại rác từ ảnh")
    st.caption("Chọn ảnh hoặc chụp một vật rác chính để nhận diện vật liệu.")
    classical = course_models(COURSE_PATH, COURSE_PATH.stat().st_mtime_ns) if COURSE_PATH.is_file() else {}
    options = ([CNN_NAME] if MODEL_PATH.is_file() else []) + list(classical)
    if not options:
        st.error("Chưa có mô hình. Chạy train_cnn.py hoặc train_course.py rồi tải lại trang.")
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

    if method == CNN_NAME:
        model, labels, temperature, threshold = deployed_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        probabilities, preview, overlay = predict_image(model, image, temperature)
    else:
        from baseline import features
        entry = classical[method]
        model, threshold = entry["model"], entry["threshold"]
        labels = model.classes_
        probabilities = model.predict_proba([features(image)])[0]
        preview = image.copy()
        preview.thumbnail((640, 480))
        overlay = None
        st.caption(f"{method} dùng màu HSV, cạnh HOG và kết cấu LBP. Các tỷ lệ bên dưới là xác suất do bộ phân loại ước lượng.")
    indices = probabilities.argsort()[::-1][:3]
    label = labels[indices[0]]
    if threshold is None:
        st.warning(f"Chưa chắc chắn. Lớp đứng đầu là {LABELS[label]}. Mô hình này chưa đạt tiêu chí để gợi ý thùng trên tập validation.")
    elif probabilities[indices[0]] < threshold:
        st.warning("Chưa chắc chắn. Hãy chụp gần hơn, đủ sáng và chỉ lấy một vật trong ảnh.")
    else:
        st.subheader(f"Dự đoán: {LABELS[label]}")
        st.write(f"Thùng gợi ý: **{BIN_GROUP[label]}**. Đối chiếu ký hiệu vật liệu và hướng dẫn thu gom tại chỗ.")
    st.markdown("**Ba loại có xác suất cao nhất**")
    for idx in indices:
        p = float(probabilities[idx])
        st.progress(p, text=f"{LABELS[labels[idx]]} · {p:.1%}")
    if method != CNN_NAME:
        st.image(preview, caption="Ảnh đầu vào")
        return
    left, right = st.columns(2)
    left.image(preview, caption="Ảnh đầu vào")
    if overlay is not None:
        right.image(overlay, caption=f"Grad-CAM · vùng đỏ đóng góp cho dự đoán {LABELS[label].lower()}")
    else:
        right.caption("Grad-CAM không có vùng đóng góp dương rõ rệt cho ảnh này.")


if __name__ == "__main__":
    main()
