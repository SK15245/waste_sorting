# ML10 · Phân loại rác thải khi thay đổi môi trường chụp

Mã nguồn được lấy từ repo gốc của nhóm
[binhan2k06-collab/machine-learning](https://github.com/binhan2k06-collab/machine-learning)
và tổ chức lại theo cấu trúc gợi ý ở mục 3.6 của đề cương
(`data/`, `notebooks/`, `src/`, `models/`, `app/`, `reports/`).
Lịch sử commit và đóng góp của từng thành viên trước khi chuyển repo nằm ở repo gốc.

## Cấu trúc thư mục

| Thư mục/file | Nội dung |
|---|---|
| `README.md`, `requirements.txt` | Hướng dẫn cài đặt và chạy; phiên bản thư viện |
| `data/` | [Hướng dẫn và script tải dữ liệu](data/README.md), `manifest.csv` (tập chia cố định). Hai file ZIP đặt trong `data/raw/` và không đưa lên Git |
| `notebooks/` | `01_eda.ipynb` (EDA, kế hoạch tiền xử lý, cách chia, chỉ số đánh giá), `02_experiments.ipynb` (đặc trưng, chéo miền, CNN, phân tích lỗi), `03_models.ipynb` (mốc 3: baseline và các mô hình trên validation, ngân sách tinh chỉnh, chọn mô hình), `04_error_analysis.ipynb` (mốc 4: kết quả test, chéo miền, Grad-CAM, 30 ảnh sai, độ trễ CPU) |
| `src/` | Tiền xử lý, đặc trưng, huấn luyện, đánh giá. `paths.py` khai báo mọi đường dẫn |
| `models/` | Mô hình đã huấn luyện: `realwaste_cnn.pt`, `realwaste_svm.joblib`, `course_classifiers.joblib` |
| `app/` | Ứng dụng demo Streamlit |
| `reports/` | Báo cáo, slide, video demo; `reports/results/` chứa bảng, hình và log sinh ra khi chạy |

Mọi lệnh bên dưới chạy từ thư mục gốc dự án (thư mục chứa README này).

## Train các thuật toán trong bài giảng

Trong PowerShell của VS Code:

```powershell
.\.venv\Scripts\python.exe -u .\src\train_course.py
```

Chương trình trích 510 đặc trưng HSV, HOG và LBP từ mỗi ảnh RGB. Bốn bộ phân loại học trên 3.327 ảnh train. Chương trình in Macro-F1 trên 714 ảnh validation cho từng cấu hình, chọn cấu hình tốt nhất của mỗi thuật toán rồi đánh giá trên 711 ảnh test. Mỗi lần chạy lưu kết quả vào [bảng đánh giá](reports/results/course/evaluation.json) và các mô hình vào `models/course_classifiers.joblib`.

| Bài giảng | Áp dụng vào ML10 |
|---|---|
| [0_Overview](https://docs.google.com/document/d/1pLRRxKq1itJUaiH-5hvwFslNDqbbVWEbzY6hAX2RIEs/edit) | Train Random Forest và hồi quy logistic đa lớp. |
| [1_Intro](https://docs.google.com/document/d/1RNC3mmPZ6Or9hH0lXEYYe8OLirrrOOI2D_jSrr009dY/edit) | Áp dụng học có giám sát cho ảnh đã gán nhãn và đánh giá trên ảnh giữ riêng. |
| [2_Classification](https://docs.google.com/document/d/1AOvurGasefgQLg8I0gPWJmZYiZDq_GPKdHcGWK37mv8/edit) | Train cây quyết định với entropy và Naive Bayes dạng Gaussian cho đặc trưng liên tục. |
| [2_Regression](https://docs.google.com/document/d/1MOpq-G-NVqa7Vapb12Mxgg84pSiCYBYDrEE7FkUMltE/edit) | Bài này dự đoán đại lượng liên tục. Chín vật liệu là nhãn phân loại, nên mô hình logistic trực tiếp học xác suất các lớp. |
| [3_Clustering](https://docs.google.com/document/d/15B4zcYY7Nmtfa4xMqIrWMhAG8kveoGjeIFbJh6eFW6I/edit) | Fit K-means với 9 cụm trên train, so cụm validation với nhãn thật bằng Adjusted Rand Index (ARI). |

Để thử, mở `app/app.py`, nhấn **▶ Run Python File**, chọn thuật toán ở **Mô hình phân loại** rồi tải ảnh lên. EfficientNet-B0 là lựa chọn mặc định. Với các mô hình bài giảng, app hiển thị ba lớp có xác suất ước lượng cao nhất. App gợi ý thùng từ ngưỡng đạt ít nhất 90% đúng trên tối thiểu 30 ảnh validation được chấp nhận. Mỗi mô hình có ngưỡng riêng, và Grad-CAM chỉ hiển thị khi chọn CNN.

## Kết quả thực nghiệm đầu tiên

SVM dùng đặc trưng màu HSV, hướng cạnh HOG và kết cấu LBP đạt Macro-F1 **0,7640** trên 711 ảnh kiểm thử RealWaste thuộc 9 lớp. Với 5 vật liệu xuất hiện trong cả hai bộ, mô hình huấn luyện trên TrashNet đạt **0,8068** khi kiểm thử trên TrashNet và **0,2411** khi chuyển sang RealWaste.

| Bộ huấn luyện | Bộ kiểm thử | Lớp | Ảnh kiểm thử | Macro-F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| RealWaste | RealWaste | 9 | 711 | 0,7640 | 76,79% |
| RealWaste | RealWaste | 5 | 463 | 0,8054 | 80,78% |
| RealWaste | TrashNet | 5 | 357 | 0,1323 | 21,57% |
| TrashNet | TrashNet | 5 | 357 | 0,8068 | 80,67% |
| TrashNet | RealWaste | 5 | 463 | 0,2411 | 27,86% |

Năm lớp chung là cardboard, glass, metal, paper và plastic. Mỗi mô hình 5 lớp được huấn luyện một lần rồi đánh giá ở cả hai miền, với cùng bộ chuẩn hóa và tham số. Bảng dùng một lần chia dữ liệu cố định. Mốc tham khảo 5-fold trong đề cương dùng cách đánh giá khác.

## Dữ liệu và cách chia

| Bộ ảnh | Kích thước | Huấn luyện | Validation | Kiểm thử | Độ sáng trung bình (0–255) |
|---|---|---:|---:|---:|---:|
| RealWaste | 524 × 524 | 3.327 | 714 | 711 | 156,69 |
| TrashNet | 512 × 384 | 1.770 | 380 | 377 | 164,80 |

Cả 7.279 ảnh đều giải mã thành công. Bộ mẫu gồm 10 ảnh cho mỗi lớp. Nhiều vật trong ảnh mẫu RealWaste nhỏ so với khung hình và nằm trên nền xám có vết bẩn. Trong mẫu TrashNet, nhiều ảnh chụp cận vật hơn, đôi khi vật chiếm gần hết khung. Những khác biệt này gợi ý các yếu tố cần kiểm tra trong các thí nghiệm tiếp theo.

Mã tính pHash 64 bit trên toàn bộ ảnh. Hai ảnh cách nhau tối đa 5 bit được nối vào cùng nhóm, kể cả khi mang nhãn khác. Có 44 cặp ứng viên. Bảng ảnh đối chiếu cho thấy cả ảnh gần như lặp lại lẫn vật khác nhau có hình dáng và nền tương tự. Các ảnh được giữ nguyên nhãn. Mỗi nhóm chỉ xuất hiện trong một tập. Thuật toán phân nhóm nhắm tỷ lệ 70/15/15 theo từng bộ và từng lớp, với seed 42. pHash vẫn có thể bỏ sót ảnh chụp cùng vật từ góc khác.

## Chạy lại trên Windows

Dùng Python 3.13. Mở PowerShell tại thư mục chứa README này. Lệnh `download_data.py` tải hai tệp ZIP vào `data/raw/` (hoặc kiểm tra SHA-256 nếu đã có). Mã đọc ảnh trực tiếp từ ZIP. Nếu ZIP nằm chỗ khác, thêm `--realwaste` và `--trashnet` với đường dẫn tương ứng.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\data\download_data.py
.\.venv\Scripts\python.exe .\src\baseline.py
```

Nguồn ảnh là [RealWaste trên UCI](https://archive.ics.uci.edu/dataset/908/realwaste) và [TrashNet trên Hugging Face](https://huggingface.co/datasets/garythung/trashnet).

## Mô hình và kết quả lưu trên đĩa

Mã thu nhỏ ảnh về 96 × 96 để tính đặc trưng thủ công. Bộ chuẩn hóa và SVM với kernel RBF được khớp trên tập huấn luyện. Mô hình dùng trọng số cân bằng lớp và chọn C trong {1, 10} theo Macro-F1 trên validation của miền huấn luyện. C được chọn bằng 10 cho cả ba mô hình. Tập kiểm thử chỉ dùng để báo cáo kết quả.

- [Danh sách ảnh, nhãn, nhóm pHash và tập chia](data/manifest.csv) và [thống kê mỗi lớp](reports/results/image_stats.csv).
- [10 ảnh mẫu mỗi lớp RealWaste](reports/results/samples_RealWaste.jpg) và [10 ảnh mẫu mỗi lớp TrashNet](reports/results/samples_TrashNet.jpg).
- [Các cặp gần trùng](reports/results/near_duplicates.csv) và [12 cặp để đối chiếu bằng mắt](reports/results/near_duplicate_samples.jpg).
- [Biểu đồ t-SNE](reports/results/tsne.png) dùng đặc trưng thủ công của 800 ảnh huấn luyện, lấy 80 ảnh mỗi lớp chung từ mỗi miền.
- [Bảng điểm chi tiết](reports/results/metrics.csv), [ma trận nhầm lẫn 9 lớp](reports/results/confusion.png) và [mô hình SVM 9 lớp](models/realwaste_svm.joblib). Để dự đoán, chuyển ảnh sang RGB, gọi hàm `features` trong `src/baseline.py` rồi truyền vector dưới dạng một hàng cho `model.predict`.

## Train CNN và mở ứng dụng trong VS Code

Trong terminal PowerShell của VS Code, chạy từ thư mục dự án. Lệnh sau train cả hai mạng và lưu các dòng loss, Macro-F1 vào log.

```powershell
.\.venv\Scripts\python.exe -u .\src\train_cnn.py | Tee-Object -FilePath .\reports\results\train_live.log
```

Mã đọc tập chia từ `data/manifest.csv`. MobileNetV3-Small và EfficientNet-B0 khởi tạo từ trọng số ImageNet. Với mỗi ảnh train, chương trình dùng ảnh gốc và một biến thể tăng cường, rồi lưu tạm đặc trưng của phần mạng đóng băng. Mỗi mạng chạy tối đa 4 epoch cho đầu phân loại với learning rate 0,001, tiếp theo tối đa 9 epoch tinh chỉnh hai khối cuối với learning rate 0,00025. Loss dùng trọng số theo tần suất lớp. Sau mỗi epoch, mã tính Macro-F1 trên validation, lưu trọng số tốt nhất và dừng giai đoạn nếu điểm không tăng sau 3 epoch liên tiếp.

Trong lần chạy ngày 09/12/2026, MobileNetV3-Small đạt Macro-F1 validation 0,8737 và EfficientNet-B0 đạt 0,8900. EfficientNet-B0 được chọn ở epoch tinh chỉnh thứ 7. Trên 711 ảnh test, mô hình đạt Macro-F1 0,9004 và accuracy 90,01%. Mỗi lần train tạo một thư mục mới trong `reports/results/cnn_runs` chứa trọng số hai mạng, lịch sử epoch, biểu đồ và kết quả đánh giá. App đọc trọng số được chọn ở `models/realwaste_cnn.pt`.

Mở ứng dụng bằng lệnh sau trong PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app\app.py --server.address 127.0.0.1
```

Chọn tệp hoặc camera. App hiện ba xác suất sau hiệu chỉnh nhiệt độ và Grad-CAM cho lớp đứng đầu. Khi xác suất cao nhất dưới 45% trong lần train này, app hiển thị “Chưa chắc chắn” và đề nghị chụp lại. Ngưỡng được chọn trên validation với mục tiêu độ chính xác tối thiểu 90% trên nhóm có gợi ý. Trên test, 691/711 ảnh nhận gợi ý thùng và độ chính xác trong nhóm này là 91,61%.

## Mở demo, slide và notebook

Trong VS Code, mở thư mục dự án rồi chọn trình thông dịch `.venv\Scripts\python.exe` trong **Python: Select Interpreter**. Mở `app/app.py`, bấm **▶ Run Python File**. Lần đầu nếu Streamlit hỏi email, nhấn Enter để bỏ trống. Trình duyệt dùng địa chỉ Local URL in trong terminal. Có thể chạy app ngay với trọng số đã lưu.

- [Slide thuyết trình](reports/Thuyet_trinh_ML10.pptx) có 12 trang và ghi chú người trình bày cho 12 phút.
- [Slide báo cáo giữa kỳ](reports/Giua_ky_ML10.pptx) có 5 trang cho mốc 3, chỉ dùng số liệu validation, kèm ghi chú người trình bày.
- [Báo cáo](reports/Bao_cao_ML10.pdf) ghi kết quả trên RealWaste và TrashNet.
- [Video demo](reports/Demo_ML10.mp4) minh họa cách chọn ảnh, đọc dự đoán và xem Grad-CAM.
- [Notebook EDA](notebooks/01_eda.ipynb), [notebook thực nghiệm](notebooks/02_experiments.ipynb) và [notebook so sánh mô hình](notebooks/03_models.ipynb) và [notebook phân tích lỗi](notebooks/04_error_analysis.ipynb) có kết quả đã chạy. Bốn notebook chỉ đọc `data/manifest.csv` và `reports/results/`, nên chạy lại được mà không cần ZIP ảnh. Để chạy lại trong VS Code, cài phần mở rộng Jupyter, chạy `.\.venv\Scripts\python.exe -m pip install ipykernel`, mở từng notebook, chọn kernel của dự án rồi bấm **Run All**.

## Phiên bản và giấy phép dữ liệu

RealWaste do Sam Single, Saeid Iranmanesh và Raad Raad công bố năm 2023, DOI 10.24432/C5SS4G, giấy phép CC BY 4.0. Dự án dùng bản ZIP với 4.752 ảnh của UCI. Ảnh minh họa đã được thu nhỏ, một số có lớp phủ Grad-CAM. [Trang dữ liệu và giấy phép](https://archive.ics.uci.edu/dataset/908/realwaste)

TrashNet của Gary Thung và Mindy Yang dùng giấy phép MIT. Thí nghiệm dùng bản `dataset-resized.zip` gồm 2.527 ảnh. [Bản phát hành](https://huggingface.co/datasets/garythung/trashnet/tree/main) · [Giấy phép gốc](https://github.com/garythung/trashnet/blob/master/LICENSE)

Lệnh dưới tải đúng bản vào `data/raw/` nếu thiếu, hoặc kiểm tra SHA-256 nếu tệp đã có. Chi tiết trong [data/README.md](data/README.md).

```powershell
.\.venv\Scripts\python.exe .\data\download_data.py
```

## Tái lập thí nghiệm

Từ thư mục dự án, tạo môi trường, cài các thư viện và chạy baseline theo phần **Chạy lại trên Windows**. Lần đầu huấn luyện CNN cần tải trọng số ImageNet. Lệnh `src/train_cnn.py` ở phần trên tạo checkpoint cho app. Các lệnh dưới sử dụng tập chia trong `data/manifest.csv` và ghi kết quả vào `reports/results/experiments`.

```powershell
.\.venv\Scripts\python.exe -u .\src\experiments.py
.\.venv\Scripts\python.exe -u .\src\tune_cnn.py
.\.venv\Scripts\python.exe -u .\src\audit_images.py
.\.venv\Scripts\python.exe .\src\confidence_interval.py
```

| Tệp | Nội dung cần đối chiếu |
|---|---|
| `features.csv`, `domain.csv` | Đóng góp của từng nhóm đặc trưng và bốn tổ hợp huấn luyện, kiểm thử trên năm lớp chung |
| `target_train_subset.csv`, `sensitivity.csv` | Những ảnh train miền đích được thêm và kết quả thử siêu tham số |
| `cnn_predictions.csv`, `error_review.csv` | Từng dự đoán của CNN và diễn giải trực quan 30 lỗi của checkpoint trong báo cáo |
| `cpu_latency.csv`, `cross_cam.jpg` | Độ trễ cùng điều kiện CPU và ví dụ Grad-CAM trên TrashNet |
| `confidence_interval.json` | Macro-F1 0,9004, khoảng tin cậy 95% từ 0,8762 đến 0,9220, bootstrap theo nhóm pHash trên 711 ảnh test với 5.000 lần lấy mẫu |

Để fine-tune tiếp từ checkpoint đã chọn và xem từng epoch, chạy `.\.venv\Scripts\python.exe -u .\src\continue_training.py`. Mỗi lần chạy ghi lịch sử riêng trong `reports/results/continuations`. Ngày 10/12/2026, ba epoch tiếp theo cho Macro-F1 validation lần lượt 0,8815, 0,8827 và 0,8737. App dùng checkpoint có Macro-F1 validation 0,8900.

## Kiểm chứng bằng ảnh quanh trường

Chụp ít nhất 45 ảnh, mỗi ảnh một vật chính, hướng đến 5 ảnh mỗi lớp khi tìm được. Tránh khuôn mặt, thẻ và thông tin cá nhân. Xác định nhãn từ vật thật rồi lưu ảnh JPG, JPEG, PNG hoặc WebP vào `field_photos/<nhãn>/`. Ví dụ `field_photos/plastic/chai_01.jpg`. Tên 9 thư mục là `cardboard`, `food organics`, `glass`, `metal`, `miscellaneous trash`, `paper`, `plastic`, `textile trash`, `vegetation`.

```powershell
.\.venv\Scripts\python.exe .\src\evaluate_field.py .\field_photos
```

Xem `reports/results/campus/evaluation.json` để biết số ảnh từng lớp, accuracy và Macro-F1 trên các lớp có mặt. `reports/results/campus/predictions.csv` lưu nhãn thật, nhãn dự đoán, độ tin cậy và cờ chưa chắc chắn cho từng ảnh. Thêm số liệu thực địa, ví dụ sai và phân công thực tế vào báo cáo trước khi nộp.
