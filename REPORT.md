# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, tổng 90 box. Trong đó car: 67, truck: 12, pedestrian: 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Chọn random với seed 42 bằng lệnh python3 tools/al.py init --seed 42
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) 
Với vật nhỏ ở xa trong cảnh ngược sáng mà không xác minh được bằng mắt có thật là người/xe hay không, tôi xóa prelabel thay vì giữ theo model.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.487 | 0.663 | 0.722 | 0.691 | 0.817 | 0.192 | 0.453 |
| round0 | 20 | 0.401 | 0.744 | 0.678 | 0.709 | 0.839 | 0.028 | 0.335 |
| round1 | 35 | 0.402 | 0.636 | 0.700 | 0.667 | 0.839 | 0.055 | 0.313 |
| round2 | 50 | 0.426 | 0.663 | 0.744 | 0.702 | 0.866 | 0.052 | 0.359 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 59 / 2 / 0 / 7 / 1 | d19_124.jpg - prelabel bỏ sót xe bán tải trắng đỗ sát lề phải.|
| round2 | 15 / 15 | 40 / 0 / 0 / 1 / 3 | d19_117.jpg - prelabel bỏ sót xe tải ở xa bên phải, lẫn vào hàng xe đỗ.|

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) 
Sau 3 vòng, AP50 car tăng từ 0.817 lên 0.866 và recall tổng tăng từ 0.722 lên 0.744, cho thấy finetune trên dữ liệu mục tiêu giúp ích cho lớp chiếm đa số. Tuy nhiên mAP50 tổng (0.426) vẫn thấp hơn baseline COCO (0.487).

- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? 
Car cải thiện nhiều nhất (AP50 tăng từ 0.817 lên 0.866). Kém nhất là truck: AP50 chỉ còn 0.052 với 11/12 box test bị bỏ sót ở round2. Lý do là trong 50 ảnh train chỉ có rất ít box truck. Dữ liệu ít và không đa dạng khiến model học kém ở lớp này.

- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) 
Lỗi bỏ sót: vd d19_280.jpg, ảnh có 5 truck trong khung nhưng round2 ko tìm thấy. Giả thuyết: các truck ở xa, nhỏ, che lẫn nhau.
Lỗi nhận nhầm: vd d19_280.jpg, model round2 dự đoán 2 box car (conf 0.77, 0.68) đè lên vị trí 2 truck trong GT (IoU 0.89, 0.86) — tức nhận nhầm truck thành car. Giả thuyết: trong 50 ảnh train chỉ có 18 box truck trong khi car có tới 114 box, khiến model nghiêng về lớp car; các truck ở xa nhỏ, khó phân biệt với xe con.

- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
 Vòng 0 tôi chọn đầy đủ kể cả các object ở xa. Dẫn đến một số box quá nhỏ so với guideline (đã sửa). Ảnh ưu tiên có thể nhận diện được dù ở xa. Đồng thời có một số chỗ thiếu object bị che khuất hoặc thiếu/ngược sáng ko được đánh (đã sửa). Model thì bỏ ảnh ở xa và gán nhãn mọi ảnh đủ gần kể cả ảnh đã quá khuất và khuất sáng. Tuy nhiên model lại nhầm nhãn ở vài object như nhầm car với truck,...

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. 
Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? 
Bộ test chỉ lấy 10 ảnh mỗi đoạn R04, R05, R06 nên kết quả chỉ đại diện cho 3 tình huống ghi này, không khái quát toàn bộ dữ liệu. 
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? 
Tôi hoàn thành đủ vòng 0, 1, 2 và dừng sau khi model tạo prelabel cho vòng 3. Nếu có thêm hai giờ, tôi sẽ (1) duyệt và train vòng 3 với 15 ảnh model đã chọn.
