# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** :yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, tổng 104 box: 85 `car`, 9 `truck`, 10 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng lệnh `py tools/al.py init --seed 42` để chọn 20 ảnh trải đều các đoạn ghi, bảo đảm khoảng cách thời gian theo công cụ. Giữ danh sách được sinh ra để có thể tái lập cách chọn.

- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):default

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.707 | 0.837 | 0.788 | 0.812 | 0.859 | 0.402 | 0.860 |
| round0 | 20 | 0.714 | 0.848 | 0.808 | 0.828 | 0.889 | 0.577 | 0.675 |
| round1 | 35 | 0.781 | 0.853 | 0.837 | 0.845 | 0.895 | 0.659 | 0.788 |
| round2 | 50 | 0.771 | 0.817 | 0.856 | 0.836 | 0.906 | 0.631 | 0.777 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 40 / 16 / 1 / 14 / 8 | `d19_288.jpg`: điểm bất định 0.9235. Giả thuyết: ảnh có nhiều đối tượng, một số box có confidence gần 0.5 nên model chưa chắc chắn. |
| round2 | 15/15 | 35 / 5 / 2 / 4 / 7 | `d19_121.jpg`: điểm bất định 0.8743. Giả thuyết: người nhỏ và xe ở xa hoặc bị cắt tại mép ảnh làm model khó nhận diện và định vị chính xác. |


## 4. Phân tích
- Model vòng 2 đạt mAP50 0.771, tăng 0.064 so với baseline 0.707. AP50 `car` tăng từ 0.859 lên 0.906; `truck` tăng từ 0.402 lên 0.631; `pedestrian` giảm từ 0.860 xuống 0.777. Recall tăng từ 0.788 lên 0.856, nhưng precision giảm từ 0.837 xuống 0.817. Vòng 1 có mAP50 cao nhất là 0.781; thêm dữ liệu ở vòng 2 chưa giúp mọi chỉ số cùng tăng.
-   `truck` cải thiện nhiều nhất, tăng 0.229 AP50, nhưng vẫn là lớp có AP50 thấp nhất ở vòng 2. Giả thuyết là hình dạng xe tải đa dạng, dễ nhầm với van hoặc pickup. Bộ test chỉ có 9 box `truck`, nên một vài lỗi cũng ảnh hưởng đáng kể đến kết quả. Lớp `pedestrian` giảm so với baseline; dữ liệu train còn ít và người nhỏ hoặc bị che có thể là nguyên nhân. 
- **Lỗi theo ID ảnh:**
  - **Bỏ sót:** Trong `d19_024.jpg`, box `pedestrian` tại khoảng (5.32, 153.40)–(15.00, 175.71) không có dự đoán cùng lớp khớp IoU ≥ 0.5 ở confidence ≥ 0.25. Giả thuyết: người nhỏ và nằm sát mép ảnh nên khó phát hiện.
  - **Nhận nhầm:** Trong `d19_100.jpg`, model dự đoán `car` với confidence 0.9002 tại khoảng (11.4, 155.1)–(87.1, 194.2), trong khi nhãn test ở vị trí tương ứng là `truck`. Giả thuyết: hình dạng xe khiến model nhầm giữa hai lớp. Đây là lỗi so với bộ nhãn test đã chốt.

- Vòng 0 dùng bộ chọn với seed 42 để lấy 20 ảnh trải đều các đoạn ghi. Vòng 1 và 2 ưu tiên ảnh có độ bất định cao, đồng thời lọc theo khoảng cách thời gian và độ tương đồng. Vì vậy, các vòng sau tập trung hơn vào những trường hợp model chưa chắc chắn thay vì chỉ lấy mẫu ban đầu. Kết quả cho thấy thêm ảnh không bảo đảm mAP50 tăng ở mọi vòng.

## 5. Giới hạn

- **Giới hạn của bộ test:** Bộ test chỉ có 30 ảnh từ ba đoạn ghi, nên chưa đại diện đầy đủ cho các điều kiện đường phố, thời tiết, ánh sáng và góc nhìn khác nhau. Số box giữa các lớp không cân bằng: 85 `car`, 9 `truck`, 10 `pedestrian`; vì vậy, vài lỗi ở lớp ít mẫu có thể làm AP50 thay đổi đáng kể. Nhãn cũng có thể còn sai sót ở đối tượng nhỏ hoặc bị che. Tôi đã xem kết quả test qua nhiều lần chỉnh nhãn train và chạy lại, nên bộ test không còn là một đánh giá độc lập hoàn toàn; kết quả cần được diễn giải thận trọng.

- **Điểm dừng và hướng tiếp theo:** Tôi dừng sau vòng 2, hoàn thành hai vòng active learning theo yêu cầu với tổng cộng 50 ảnh train. Model cuối đạt mAP50 0.771 so với baseline 0.707. Nếu có thêm hai giờ, tôi sẽ rà có hệ thống các trường hợp gán nhãn khó, ưu tiên xe tải và người bị che, đồng thời chuẩn bị bộ validation riêng để thử nghiệm. Tôi sẽ giữ nguyên bộ test đã chốt và không chọn cấu hình chỉ dựa vào điểm test.
