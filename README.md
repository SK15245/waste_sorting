# ML10 · Phân loại rác thải khi thay đổi môi trường chụp

## Mở nhanh trong VS Code

Mở thư mục D:\HOCMAY, chọn app/app.py và bấm Run Python File. Trong PowerShell có thể dùng hai lệnh sau.

    Set-Location D:\HOCMAY
    .\.venv\Scripts\python.exe .\app\app.py

| Thư mục | Nội dung |
|---|---|
| [app](app/app.py) | Ứng dụng Streamlit, chọn ảnh hoặc camera |
| [data](data/README.md) | Dữ liệu gốc, tập chia, ảnh bổ sung và ảnh tự chụp |
| [notebooks](notebooks) | 01 khám phá dữ liệu, 02 thực nghiệm, 03 so sánh mô hình, 04 phân tích lỗi. ML10_experiments lưu thí nghiệm tổng hợp của HOCMAY |
| [src](src) | Mã nguồn xử lý ảnh, huấn luyện, đánh giá và cấu hình đường dẫn trong paths.py |
| [models](models) | CNN, SVM và bốn bộ phân loại trong bài giảng |
| [reports](reports) | Bản Word, PDF, slide, video, tài liệu giải thích và kết quả thực nghiệm |

Các bản huấn luyện mở rộng nằm cùng nhật ký trong reports/results/accuracy_runs và reports/results/full_data. App ưu tiên mô hình mở rộng nếu có đủ trọng số bộ mã hóa cục bộ. Khi chưa có trọng số, app dùng EfficientNet-B0. Giữ nguyên .venv và .cache khi sắp xếp thư mục trên máy này.

[Slide giữa kỳ](reports/Giua_ky_ML10.pptx) lấy từ HOCMAYREAL.zip. [Bản giữa kỳ đã soạn riêng](reports/Bao_cao_ML10_Moc_1_2_3.pptx) và [bản trình bày cuối kỳ](reports/Thuyet_trinh_ML10.pptx) được lưu riêng. Các tài liệu cũ có thể nhắc đến đường dẫn trước khi sắp xếp. Dùng các lệnh trong README này để chạy mã hiện tại.

## Tình trạng theo đề ML10

- Bước 1–3 gồm thống kê, chia nhóm ảnh gần trùng, trích đặc trưng và đo đóng góp HSV, HOG, LBP.
- Bước 4 đã huấn luyện SVM, hồi quy logistic trên đặc trưng sâu, MobileNetV3-Small và EfficientNet-B0. Trên 711 ảnh RealWaste, EfficientNet-B0 đúng 640 ảnh (90,01%), Macro-F1 đạt 0,9004, vượt mốc 0,85.
- Bước 5 có [bốn phép đánh giá chéo miền và hai cách giảm sụt điểm](reports/results/experiments/domain.csv). Bước 6 có [ứng dụng Streamlit](app/app.py) cho phép tải ảnh hoặc dùng camera.
- Bước 7 đã có [phân tích 30 lỗi](reports/results/experiments/error_review.csv), embedding và Grad-CAM. Còn thiếu ảnh tự chụp quanh trường. Xem bảng thu ảnh cuối trang.
- [Tài liệu bàn giao](reports) cần cập nhật sau khi đủ ảnh. Nhóm tự điền thông tin bìa, phân công trang 21 và kiểm tra lịch sử đóng góp trước khi đồng bộ lên [kho Git](https://github.com/binhan2k06-collab/machine-learning).

## Thí nghiệm mở rộng hướng tới accuracy 98%

Mức 98,59% chỉ áp dụng cho ảnh RealWaste gốc của bản đánh giá mở rộng. Nhóm đã xem điểm trên cùng tập test qua nhiều lượt thử nên cần kiểm chứng trên ảnh mới. Bản triển khai đã học cả 7.279 ảnh. Điểm này không thể dùng để dự báo độ chính xác khi chụp quanh trường.

Mô hình được chọn kết hợp ba mạng nơ-ron trên đặc trưng DINOv2 và SigLIP2 với điểm dự đoán từ EfficientNet-B0. Cấu hình đạt 96,78% trên 714 ảnh validation RealWaste. Với 5.097 ảnh train từ hai bộ dữ liệu, bản đánh giá đoán đúng 697/711 ảnh test RealWaste gốc (98,03%). Sau khi khóa cấu hình và train lại trên 6.191 ảnh, kết quả trên cùng tập test như sau.

| Tập test | Ảnh gốc | Ảnh tối có nhiễu | Ảnh mờ |
|---|---:|---:|---:|
| RealWaste (711 ảnh) | 98,59% | 93,11% | 93,95% |
| TrashNet (377 ảnh) | 96,29% | 92,57% | 93,90% |

Trên ảnh RealWaste gốc, 701 dự đoán đúng và 10 dự đoán sai. Các điểm tính trên tất cả ảnh, gồm cả trường hợp có độ tin cậy thấp. [Điểm của bản đánh giá](reports/results/accuracy_runs/20261210-235541-152477/refit_before_test/metrics.json) · [Dự đoán từng ảnh](reports/results/accuracy_runs/20261210-235541-152477/refit_before_test/test_predictions.csv)

Chạy lệnh sau trong PowerShell của VS Code để huấn luyện và so sánh các bộ phân loại trên đặc trưng DINOv2. Mục tiêu là dự đoán đúng nhãn đứng đầu trên tất cả ảnh RealWaste, tính cả những ảnh mà app báo chưa chắc chắn.

```powershell
cd D:\HOCMAY
.\.venv\Scripts\python.exe -u .\src\train_accuracy.py
```

Chương trình học trên tập train theo nhóm ảnh, chọn cấu hình trên 714 ảnh validation RealWaste và đánh giá cấu hình đã chọn trên 711 ảnh test. Để đạt 98% test cần ít nhất 697 ảnh đúng. Việc đạt hoặc chưa đạt được ghi ở `goal_reached_on_test` trong `reports/results/accuracy_runs/<lượt>/metrics.json`. Tệp `test_predictions.csv` lưu từng dự đoán để đối chiếu.

Các cấu hình gồm hồi quy logistic, hồi quy ridge với kernel Gaussian và mạng nơ-ron. Nếu đặc trưng cố định chưa đạt mục tiêu validation, chương trình tinh chỉnh khối cuối của DINOv2, theo dõi điểm sau từng epoch và dừng sau bảy epoch liên tiếp không cải thiện. Script thử kết hợp điểm DINOv2 với EfficientNet đã có. Khi accuracy validation cao hơn mô hình đang dùng, app và script chấm ảnh chuyển sang checkpoint mới. Bản phục vụ dự đoán được khớp trên cả 7.279 ảnh sau giai đoạn đánh giá. Bộ ảnh giữ riêng chỉ đo phiên bản đánh giá; ảnh thực địa mới dùng để kiểm tra trực tiếp phiên bản triển khai.

Phụ thuộc bổ sung là Transformers trong `requirements.txt`. Ở lần đầu, script tải trọng số công khai về `.cache/dinov2-base`; các lần sau có thể dùng bản lưu trên đĩa. Khi chuyển máy, sao chép thư mục trọng số này hoặc chạy `.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from pathlib import Path; from waste_dino import encoder; encoder(Path.cwd(), 'cpu', download=True)"` từ thư mục dự án. [Nguồn trọng số DINOv2](https://huggingface.co/facebook/dinov2-base)

Để thử bộ trích đặc trưng thứ hai, chạy các lệnh sau theo thứ tự. SigLIP2 dùng ảnh 384 × 384 và lưu trọng số trong `.cache/siglip2-base-384`. Lượt đầu học các bộ phân loại trên đặc trưng ghép. Lượt thứ hai lấy trung bình điểm từ ba mạng nơ-ron học riêng trên DINOv2, SigLIP2 và đặc trưng ghép. Mỗi lượt chỉ cập nhật mô hình của app khi accuracy validation tăng. [Nguồn trọng số SigLIP2](https://huggingface.co/google/siglip2-base-patch16-384)

```powershell
.\.venv\Scripts\python.exe -u .\src\train_accuracy.py --siglip
.\.venv\Scripts\python.exe -u .\src\train_accuracy.py --ensemble
.\.venv\Scripts\python.exe -u .\src\refit_accuracy.py
```

Lệnh cuối giữ nguyên cấu hình và số epoch đã chọn, huấn luyện lại bằng 6.191 ảnh train + validation rồi chấm trên tập test. Kết quả và dự đoán từng ảnh ở `refit_before_test/` trong thư mục lượt được chọn. App dùng checkpoint `deployed.pt` ở thư mục cha, được huấn luyện trên đủ 7.279 ảnh.

## Mô hình EfficientNet-B0 trong app

Để **train tiếp** từ cặp trọng số hiện hành, mở PowerShell trong VS Code:

```powershell
cd D:\HOCMAY
.\.venv\Scripts\python.exe -u .\src\continue_full_data.py
```

Script tinh chỉnh hai khối cuối của EfficientNet-B0 và đầu phân loại. Mỗi epoch dùng ảnh gốc, một bản thay đổi độ sáng kèm nhiễu và một bản làm mờ kèm thay đổi tương phản. Macro-F1 được tính riêng cho mỗi bộ dữ liệu trên ảnh gốc, ảnh tối có nhiễu và ảnh mờ. Trung bình của sáu điểm validation quyết định epoch được chọn. Khi điểm tăng so với trọng số đầu lượt, script chạy tiếp đúng số epoch đã chọn trên 7.279 ảnh, lưu cặp checkpoint và bảng điểm trong `reports/results/full_data/runs/`. Tệp `reports/results/full_data/active_run.txt` chỉ đến phiên bản EfficientNet đang dùng. Lượt huấn luyện gốc bên dưới có thể tái lập riêng bằng `src/train_full_data.py`.

Mở `app/app.py` rồi nhấn **▶ Run Python File**. App mặc định dùng lượt được chọn trong `reports/results/accuracy_runs/active_run.txt`. Để thử mô hình trước đó, chọn **Logistic Regression + EfficientNet-B0** từ danh sách. EfficientNet-B0 trích 1.280 đặc trưng ảnh và bộ hồi quy logistic đa lớp học trên các đặc trưng đó. App hiển thị top 3, ảnh gốc và Grad-CAM. Nhãn chung `trash` của TrashNet được học riêng. Khi nhãn đó đứng đầu hoặc độ tin cậy thấp, app đề nghị chụp lại.

Để chạy lại từ checkpoint EfficientNet-B0 của thí nghiệm gốc và hai tệp ZIP:

```powershell
cd D:\HOCMAY
.\.venv\Scripts\python.exe -u .\src\train_full_data.py
```

Script đối chiếu manifest với từng ZIP và giữ toàn bộ 4.752 ảnh RealWaste cùng 2.527 ảnh TrashNet. Năm nhãn vật liệu chung dùng cùng tên. Để tập nhận diện ảnh khó, mỗi ảnh huấn luyện có hai phiên bản thay đổi ngẫu nhiên độ sáng, độ mờ, nhiễu hạt, vùng cắt hoặc hướng lật bên cạnh ảnh gốc.

- **Thí nghiệm đánh giá** giữ nguyên phân hoạch theo nhóm pHash. Đầu phân loại học từ 5.097 ảnh train. Script chọn hệ số C theo Macro-F1 trung bình của hai bộ trên ba điều kiện validation, rồi đo trên các ảnh test được giữ riêng. Các điều kiện gồm ảnh gốc, ảnh giảm độ sáng còn 60% kèm nhiễu Gaussian và ảnh làm mờ Gaussian. Cả ba điều kiện dùng cùng danh sách ảnh trong mỗi tập. Điểm và cấu hình nằm trong [metrics.json](reports/results/full_data/metrics.json), trọng số đánh giá ở `reports/results/full_data/evaluation_model.pt`.
- **Mô hình dùng trong app** khớp lại bộ phân loại đã chọn trên đủ 7.279 ảnh gốc và 14.558 biến thể. Trọng số nằm trong `reports/results/full_data/deployed.pt`. Bộ trích đặc trưng được giữ cố định. Nhiệt độ và ngưỡng tin cậy lấy từ giai đoạn validation. Đánh giá trực tiếp phiên bản này cần ảnh mới, chẳng hạn ảnh quanh trường.

## Train các thuật toán trong bài giảng

Trong PowerShell của VS Code:

```powershell
cd D:\HOCMAY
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

Để thử, mở `app/app.py`, nhấn **▶ Run Python File**, chọn thuật toán ở **Mô hình phân loại** rồi tải ảnh lên. Các mô hình chỉ dùng đặc trưng thủ công được xếp theo Macro-F1 validation. Trong lần train này, Random Forest có 160 cây và đứng đầu với Macro-F1 validation 0,7678. Trên 711 ảnh test, mô hình đạt Macro-F1 0,7692 và accuracy 77,07%. Bạn có thể chuyển sang EfficientNet-B0 để xem Grad-CAM. Với các mô hình bài giảng, app hiển thị ba lớp có xác suất ước lượng cao nhất. App gợi ý thùng từ ngưỡng đạt ít nhất 90% đúng trên tối thiểu 30 ảnh validation được chấp nhận. Mỗi mô hình có ngưỡng riêng, và Grad-CAM hiển thị cho hai lựa chọn dùng EfficientNet-B0.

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

Dùng Python 3.13. Mở PowerShell tại thư mục chứa README này. Hai tệp ZIP được đọc trực tiếp. Có thể thay hai đường dẫn cuối bằng vị trí tải trên máy khác.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\baseline.py --realwaste "D:\HOCMAY\data\raw\realwaste.zip" --trashnet "D:\HOCMAY\data\raw\dataset-resized.zip"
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
cd D:\HOCMAY
.\.venv\Scripts\python.exe -u .\src\train_cnn.py | Tee-Object -FilePath .\reports\results\train_live.log
```

Mã đọc tập chia từ `data/manifest.csv`. MobileNetV3-Small và EfficientNet-B0 khởi tạo từ trọng số ImageNet. Với mỗi ảnh train, chương trình dùng ảnh gốc và một biến thể tăng cường, rồi lưu tạm đặc trưng của phần mạng đóng băng. Mỗi mạng chạy tối đa 4 epoch cho đầu phân loại với learning rate 0,001, tiếp theo tối đa 9 epoch tinh chỉnh hai khối cuối với learning rate 0,00025. Loss dùng trọng số theo tần suất lớp. Sau mỗi epoch, mã tính Macro-F1 trên validation, lưu trọng số tốt nhất và dừng giai đoạn nếu điểm không tăng sau 3 epoch liên tiếp.

Trong lần chạy ngày 09/12/2026, MobileNetV3-Small đạt Macro-F1 validation 0,8737 và EfficientNet-B0 đạt 0,8900. EfficientNet-B0 được chọn ở epoch tinh chỉnh thứ 7. Trên 711 ảnh test, mô hình đạt Macro-F1 0,9004 và accuracy 90,01%. Mỗi lần train tạo một thư mục mới trong `reports/results/cnn_runs` chứa trọng số hai mạng, lịch sử epoch, biểu đồ và kết quả đánh giá. Khi chọn CNN, app đọc trọng số ở `models/realwaste_cnn.pt`.

Mở ứng dụng bằng lệnh sau trong PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app\app.py --server.address 127.0.0.1
```

Khi chọn EfficientNet-B0, tải ảnh hoặc dùng camera để xem ba xác suất sau hiệu chỉnh nhiệt độ và Grad-CAM cho lớp đứng đầu. Khi xác suất cao nhất dưới 45% trong lần train này, app hiển thị “Chưa chắc chắn” và đề nghị chụp lại. Ngưỡng được chọn trên validation với mục tiêu độ chính xác tối thiểu 90% trên nhóm có gợi ý. Trên test, 691/711 ảnh nhận gợi ý thùng và độ chính xác trong nhóm này là 91,61%.

## Mở demo, slide và notebook

Trong VS Code, mở thư mục dự án rồi chọn trình thông dịch `.venv\Scripts\python.exe` trong **Python: Select Interpreter**. Mở `app/app.py`, bấm **▶ Run Python File**. Lần đầu nếu Streamlit hỏi email, nhấn Enter để bỏ trống. Trình duyệt dùng địa chỉ Local URL in trong terminal. Có thể chạy app ngay với trọng số đã lưu.

- [Slide thuyết trình](reports/Thuyet_trinh_ML10.pptx) có 14 trang và ghi chú người trình bày cho 12 phút.
- [Báo cáo Word](reports/Bao_cao_ML10.docx) dùng để chỉnh sửa và cập nhật số liệu ảnh thực tế. [Bản PDF](reports/Bao_cao_ML10.pdf) có 22 trang. Từ điển dữ liệu và bảng chất lượng nằm ở mục 3.1, trang 5. Sau mỗi lần chỉnh sửa, xuất lại PDF từ bản Word mới nhất.
- [Video demo](reports/Demo_ML10.mp4) minh họa cách chọn ảnh, đọc dự đoán và xem Grad-CAM.
- [Notebook](notebooks/ML10_experiments.ipynb) có kết quả đã chạy. Để chạy lại trong VS Code, cài phần mở rộng Jupyter, chạy `.\.venv\Scripts\python.exe -m pip install ipykernel`, mở notebook, chọn kernel của dự án rồi bấm **Run All**.

## Phiên bản và giấy phép dữ liệu

RealWaste do Sam Single, Saeid Iranmanesh và Raad Raad công bố năm 2023, DOI 10.24432/C5SS4G, giấy phép CC BY 4.0. Dự án dùng bản ZIP với 4.752 ảnh của UCI. Ảnh minh họa đã được thu nhỏ, một số có lớp phủ Grad-CAM. [Trang dữ liệu và giấy phép](https://archive.ics.uci.edu/dataset/908/realwaste)

TrashNet của Gary Thung và Mindy Yang dùng giấy phép MIT. Thí nghiệm dùng bản `dataset-resized.zip` gồm 2.527 ảnh. Tên bản lưu cục bộ là `dataset-resized.zip`. [Bản phát hành](https://huggingface.co/datasets/garythung/trashnet/tree/main) · [Giấy phép gốc](https://github.com/garythung/trashnet/blob/master/LICENSE)

Trên máy đang dùng, hai tệp nằm ở `D:\HOCMAY\data\raw`. Lệnh dưới kiểm tra SHA-256 nếu tệp đã có hoặc tải đúng bản nếu thiếu.

```powershell
.\.venv\Scripts\python.exe .\data\download_data.py --folder "D:\HOCMAY\data\raw"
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

## Huấn luyện bổ sung và kiểm tra ứng dụng

Lần chạy lại bốn thuật toán bài giảng dùng 3.327 ảnh train, 714 ảnh validation và ghi vào reports/results/course/validation_repeat.json. Lệnh này giữ nguyên kết quả test đã lưu.

~~~powershell
cd D:\HOCMAY
.\.venv\Scripts\python.exe -u .\src\train_course.py --validation-only
~~~

Khi đổi máy, cần cài các thư viện, sao chép checkpoint và tải hai bộ trọng số nếu chưa có trong .cache.

~~~powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from pathlib import Path; from waste_dino import encoder; from waste_siglip import vision_model; encoder(Path.cwd(),'cpu',download=True); vision_model(Path.cwd(),'cpu',download=True)"
~~~

Để huấn luyện lại hai bộ phân loại bổ sung, cần có checkpoint tổ hợp đang dùng và các ảnh theo danh mục data/material_examples/manifest.csv và data/container_examples/manifest.csv. Chạy theo thứ tự dưới đây sẽ cập nhật hai tệp adapter.pt. Không cần chạy lại nếu chỉ muốn dùng app.

~~~powershell
$run = (Get-Content .\reports\results\accuracy_runs\active_run.txt -Raw).Trim()
.\.venv\Scripts\python.exe .\src\train_material.py .\data\material_examples ".\reports\results\accuracy_runs\$run\material"
.\.venv\Scripts\python.exe .\src\train_containers.py
~~~

Bộ chai, lon dùng 146 ảnh cắt theo nhãn [TACO](https://github.com/pedropro/TACO), gồm 90 ảnh train, 28 validation, 28 test. Xem đường dẫn và mã chú thích trong [danh mục](data/container_examples/manifest.csv), kiểm tra giấy phép từng ảnh trước khi phân phối. Số ảnh đúng tăng từ 25 lên 27 trên 28 ảnh test. Trên RealWaste tối có nhiễu, số ảnh đúng giảm từ 661 còn 659 trên 711. [Kết quả chi tiết](reports/results/accuracy_runs/20261210-235541-152477/containers/metrics.json). Ngưỡng báo chưa chắc chắn của bản tổ hợp là 50%.

## Kiểm chứng bằng ảnh quanh trường


Lưu trong D:\HOCMAY\data\Thực tế, mỗi ảnh ở đúng một thư mục con. Ví dụ D:\HOCMAY\data\Thực tế\metal\lon_01.jpg. Chấp nhận JPG, JPEG, PNG và WebP.

Bước 7 yêu cầu ít nhất 45 ảnh rác tự chụp quanh trường, từ 5 ảnh mỗi lớp nếu tìm được. Bảng này tính theo 4 ảnh thử hiện có, với điều kiện cả 4 đều hợp lệ.

| Thư mục | Loại rác và ví dụ | Đang có | Chụp thêm |
|---|---|---:|---:|
| cardboard | Bìa carton, thùng giấy sóng | 0 | 5 |
| food organics | Thức ăn thừa, vỏ chuối | 0 | 5 |
| glass | Chai, lọ thủy tinh | 0 | 5 |
| metal | Lon nhôm, hộp thiếc | 1 | 4 |
| miscellaneous trash | Rác hỗn hợp, bao bì nhiều lớp | 0 | 5 |
| paper | Giấy nháp, báo cũ | 1 | 4 |
| plastic | Chai, cốc nhựa | 2 | 3 |
| textile trash | Vải vụn, quần áo bỏ đi | 0 | 5 |
| vegetation | Lá khô, cành cây rụng | 0 | 5 |
| Tổng | | 4 | 41 |

Chụp rõ một vật chính, ưu tiên các vật khác nhau. Xác định chất liệu thật trước khi xem dự đoán. Tránh mặt người, mã sinh viên, số điện thoại và thông tin cá nhân. Chỉ nộp bản đã kiểm tra quyền riêng tư. Không đếm ảnh cắt và ảnh gốc thành hai mẫu. Nếu ảnh thử không phải rác quanh trường, thay bằng ảnh mới.

Bộ ảnh này dành riêng để đánh giá ứng dụng. Không đưa vào dữ liệu huấn luyện.

Bản thử nhận đúng 2/4 ảnh gốc và 3/4 ảnh đã chuẩn bị sau khi cắt bớt nền ảnh chai. Bình đen bằng kim loại vẫn bị nhận nhầm là nhựa. Ảnh gốc có mặt người cần loại bỏ hoặc thay bằng bản đã cắt khi nộp. Bản đã chuẩn bị nằm trong reports/results/campus/photos. Kết quả tương ứng ở reports/results/campus/original và reports/results/campus.

Lệnh sau đánh giá ảnh mới và ghi riêng kết quả vào reports/results/campus/latest để giữ các bảng thử ban đầu. Chỉ chấm bộ cuối sau khi loại hoặc thay ảnh không hợp lệ. Đối chiếu predictions.csv và evaluation.json rồi cập nhật báo cáo, notebook, slide và video.

~~~powershell
cd D:\HOCMAY
.\.venv\Scripts\python.exe .\src\evaluate_field.py ".\data\Thực tế" --output .\reports\results\campus\latest
~~~
