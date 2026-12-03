# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline`, `round0`, `round1` và `round2`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):** 30 ảnh (trong đó 2 ảnh không có vật đạt ngưỡng ≥ 16 px là `d19_139.jpg`, `d19_267.jpg`), tổng **107 box**: `car` **85**, `truck` **12**, `pedestrian` **10**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 9` để chọn ngẫu nhiên 20 ảnh từ `pool`, trải đều qua các đoạn ghi và đảm bảo hai ảnh cùng đoạn cách nhau tối thiểu 3 giây. Cách này giúp tập train ban đầu tránh trùng lặp khung hình liên tiếp và bao phủ nhiều bối cảnh ánh sáng, ngã tư, làn xe khác nhau.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Xe nhà di động / RV thân hộp lớn dựng trên khung gầm xe tải (`d19_272.jpg` ở bộ test; `d19_117.jpg`, `d19_192.jpg` ở vòng 0) được gán nhất quán vào lớp `truck`.
  - Với xe bán tải (pickup) có khung giá sắt cao phía trên thùng tiêu chuẩn (`d19_037.jpg` ở test, `d19_159.jpg` ở vòng 0), giữ lớp `car` đúng guideline và vẽ box ôm sát phần thân/cabin xe để tránh gom nhiều nền cây phía trên khung giá rỗng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.696 | 0.837 | 0.766 | 0.800 | 0.864 | 0.330 | 0.892 |
| round0 | 20 | 0.752 | 0.895 | 0.794 | 0.842 | 0.921 | 0.458 | 0.877 |
| round1 | 35 | 0.804 | 0.936 | 0.822 | 0.876 | 0.953 | 0.583 | 0.877 |
| round2 | 50 | 0.709 | 0.850 | 0.794 | 0.821 | 0.918 | 0.679 | 0.532 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 46 / 10 / 1 / 11 / 9 | `d19_043.jpg` (uncertainty `0.8971`): model dự đoán trùng cả `car` và `truck` cho cùng một xe tải trắng ở mép trái và báo nhầm `truck` lên tán cây; `d19_232.jpg` (`0.8829`): giao lộ đông xe kèm rơ-moóc khung lưới đen che khuất xe kéo. |
| round2 | 15 / 15 | 27 / 1 / 2 / 9 / 5 | `d19_137.jpg` (uncertainty `0.8860`): model nhận nhầm 3 box `pedestrian` trên biển báo và cọc tiêu công trường; `d19_167.jpg` (`0.6869`): model nhận nhầm rơ-moóc khung lưới là `car` đồng thời bỏ sót xe tải thùng trắng phía sau. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `baseline` đạt `mAP50 = 0.696` (`F1 = 0.800`), trong đó `car = 0.864`, `pedestrian = 0.892`, nhưng `truck` rất thấp (`0.330`, tới `9 FP`) vì trọng số COCO thường nhầm xe buýt, pickup lớn và rơ-moóc thành `truck`.
  - Sau khi huấn luyện theo đúng guideline, cả 3 vòng đều vượt `baseline` về `mAP50` và `F1`: `round0` đạt `0.752` (+0.056), `round1` đạt đỉnh `0.804` (+0.108, `F1 = 0.876`, `car = 0.953`, `truck = 0.583`, `pedestrian = 0.877`), và `round2` đạt `0.709` (+0.013, `F1 = 0.821`) với `truck` tiếp tục tăng mạnh lên `0.679`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất là `truck`:** AP50 tăng đều qua từng vòng từ `0.330` (`baseline`) → `0.458` (`round0`) → `0.583` (`round1`) → `0.679` (`round2`, tăng **+0.349**), còn `FP` giảm từ 9 xuống 2. Nguyên nhân là model học được đúng ranh giới quy ước của bài: phân biệt xe tải/van giao hàng thân kín với pickup (`car`), xe buýt và rơ-moóc (bỏ).
  - **Kém nhất ở vòng cuối là `pedestrian`:** AP50 giữ ổn định quanh `0.877` ở `round0`–`round1` nhưng tụt xuống `0.532` ở `round2` (`tp` giảm từ 7 xuống 6, `fp` tăng vọt từ 2 lên 7). Kiểm tra `results/round2/test_predictions.csv` cho thấy ở `round2`, model đột ngột gán nhầm tới 5 xe con cận cảnh kích thước rất lớn (như `d19_084.jpg`, `d19_111.jpg`, `d19_115.jpg`, `d19_272.jpg`) thành `pedestrian` với độ tin cậy cao (`0.62–0.88`). Giả thuyết: toàn tập train có rất ít mẫu `pedestrian` kích thước lớn; khi vòng 2 bổ sung một mẫu `pedestrian` rất lớn trong vùng bóng tối (`d19_223.jpg`, cao 103 px) với `freeze=23` (chỉ cập nhật đầu phát hiện trên 50 ảnh), head phát hiện cỡ lớn bị quá khớp/nhiễu lớp trên các vật tối cỡ lớn.
- **Lỗi theo ID ảnh (đối chiếu `results/round2/test_predictions.csv` và `labels/test.xml` ở ngưỡng `conf ≥ 0.25`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — bỏ sót `pedestrian` tại `(369, 132, 380, 165)` (cao 33 px) đứng trên vỉa hè bên phải dưới tán cây râm. **Giả thuyết:** người mặc đồ tối đứng ngược sáng trong vùng bóng râm đậm, độ tương phản với thân cây phía sau rất thấp nên model không đạt đủ độ tin cậy ≥ 0,25. (Ngoài ra, các xe ở xa sát ngưỡng 16 px như `d19_035.jpg` và `d19_068.jpg` cũng dễ bị bỏ sót.)
  - **Ví dụ nhận nhầm (FP):** `d19_253.jpg` — nhận nhầm người đang ngồi đạp xe đạp vàng ở mép phải `(439, 124, 466, 183)` là `pedestrian` (`conf = 0.636`). **Giả thuyết:** hình dáng thân người trên xe đạp rất giống người đi bộ và trong 50 ảnh train hầu như không có đủ mẫu âm tính là người đi xe đạp để model học loại trừ theo guideline. Bên cạnh đó, `d19_111.jpg` có lỗi nhận nhầm xe con đen cận cảnh `(106, 136, 242, 242)` là `pedestrian` (`conf = 0.881`) do nhiễu ở đầu phát hiện cỡ lớn như phân tích trên.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ảnh vòng 0 chọn ngẫu nhiên trải đều các đoạn ghi nên đa phần là cảnh đường thoáng, xe tách biệt rõ ràng.
  - Ngược lại, ảnh model chọn ở vòng 1 và vòng 2 tập trung rõ vào các ca khó đúng điểm yếu của model: xe kéo rơ-moóc khung lưới đen (`d19_047`, `d19_075`, `d19_167`, `d19_230`, `d19_232`), xe buýt dễ nhầm `truck` (`d19_093`), biển báo và cọc tiêu công trường dễ nhầm `pedestrian` (`d19_137`), bóng râm đậm (`d19_129`, `d19_223`) và 2 ảnh trống không có vật (`d19_039`, `d19_061`). Nhờ đó số box cần sửa giảm dần từ vòng 1 (`46` giữ / `31` sửa-thêm-xóa) sang vòng 2 (`27` giữ / `17` sửa-thêm-xóa).

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Số lượng mẫu kiểm thử rất nhỏ, đặc biệt ở 2 lớp thiểu số (`truck`: 12 box, `pedestrian`: 10 box). Chỉ cần sai lệch 1–2 box cũng làm AP50 nhảy 10–15 điểm phần trăm và kéo mAP50 biến động mạnh (như cú giảm `pedestrian` ở vòng 2).
  - Cả 30 ảnh chỉ đến từ 3 đoạn ghi ban ngày, thời tiết khô ráo ở khu đô thị Mỹ nên kết quả đo không đại diện cho khả năng tổng quát hóa sang điều kiện ban đêm, trời mưa, cao tốc hay mật độ giao thông khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning bắt buộc theo tiến độ bài lab, lớp `truck` đã cải thiện rõ rệt (+0.349 so với baseline) và bắt đầu thấy dấu hiệu dao động hiệu năng trên lớp ít mẫu (`pedestrian`) khi dữ liệu train còn nhỏ.
  - Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp **vòng 3** từ `selections/round3.txt` để bổ sung thêm các mẫu `pedestrian` đa dạng kích thước và mẫu âm tính khó (người đi xe đạp, xe buýt, rơ-moóc), (2) tách một tập validation nhỏ trong pool để phát hiện sớm hiện tượng overfit ở đầu phát hiện theo từng lớp thay vì chỉ nhìn kết quả cuối, và (3) rà soát lại sự cân bằng số lượng mẫu giữa 3 lớp trước khi huấn luyện lại.
