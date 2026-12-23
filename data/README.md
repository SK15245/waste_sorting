# Dữ liệu ML10

- Thư mục raw chứa realwaste.zip và dataset-resized.zip. Chạy lệnh bên dưới từ gốc dự án để tải hoặc xác minh SHA-256 của hai tệp.
- manifest.csv ghi nhãn, nguồn ảnh, mã nhóm pHash và tập chia cố định của 7.279 ảnh.
- Thực tế chứa ảnh tự chụp trong 9 thư mục nhãn. Giữ ảnh này ngoài tập huấn luyện và ngoài Git.
- material_examples và container_examples chứa các ví dụ dùng để huấn luyện bổ sung. Chỉ lưu danh mục ảnh trên Git.

    .\.venv\Scripts\python.exe .\data\download_data.py

Nguồn [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) của Single, Iranmanesh và Raad (CC BY 4.0) và [TrashNet](https://huggingface.co/datasets/garythung/trashnet) của Gary Thung và Mindy Yang (MIT).
