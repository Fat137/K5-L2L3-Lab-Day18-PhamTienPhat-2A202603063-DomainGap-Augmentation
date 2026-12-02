# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603063
Link fork GitHub: https://github.com/Fat137/K5-L2L3-Lab-Day18-PhamTienPhat-2A202603063-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab GPU T4 cho `real_only`, `synth_only`, `thu1`; máy cá nhân CPU cho `thu2`–`thu5`. Cùng seed 0, cùng bộ nhãn (hash `c3e2c3d015dc`).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Box sau rà | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 141 (109 car, 32 person) | 140 | 0 | 1 | 3 |
| real_train (30 ảnh) | 149 (137 car, 12 person) | 147 | 0 | 2 | 30 |

Lỗi lớn nhất của YOLO26x là gán **mui xe ghi hình** (dải đen có vệt phản chiếu xanh ở đáy ảnh) thành `car`. Lỗi này lặp lại ở gần như mọi ảnh train: 28/30 box bị xóa trong `real_train` là mui xe, ví dụ `r047`, `r050`, `r061` mỗi ảnh có hai box rộng khoảng 260 px nằm sát mép dưới. Ở tập test có hai box như vậy ở `r019` và `r030`. Nếu giữ, model sẽ học nhận mui xe là ô tô và AP50 trên test bị đo sai vì có những "ô tô" không tồn tại. Lỗi thứ hai là gán thừa: `r031` có box `car` ở mép phải (426,140)–(474,167) thực ra là biển báo/vật sau cây, nên đã xóa. Lỗi thứ ba là bỏ sót: `r053` thiếu chiếc xe van trắng đỗ sau bụi cây, `r058` thiếu một người đi bộ nhỏ cạnh vạch qua đường.

Trường hợp khó là `r033`: một chiếc ô tô đỗ ở mép phải, bị khung ảnh cắt và bị bụi cây che gần hết, chỉ thấy phần đầu xe khoảng 31×31 px. Tôi quyết định **thêm** box (449,158)–(480,189) vì phần nhìn thấy lớn hơn ngưỡng 12×12 px và vẫn nhận ra là ô tô, và box chỉ ôm phần nhìn thấy chứ không đoán phần bị che.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 53.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.4 | 60.1 | 34.7 | 74.2 |
| synth_only | 46.9 | 51.1 | 42.7 | 100.0 |

Model chỉ học ảnh mô phỏng đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ 46.9 trên ảnh thật, tức gap 53.1 điểm. Precision của `synth_only` cao (92.7) nhưng recall thấp (36.2): model rất chắc chắn với những gì nó thấy, nhưng bỏ qua phần lớn vật thể thật. Trong `results/synth_only_misses.jpg`, ảnh bị sót nhiều nhất là `r028` (sót 15/17 vật): cả dãy ô tô đỗ sát nhau bên trái, chiếc bán tải trắng bên phải và ba người đi bộ đều là khung đỏ. `r032` sót 10/11 vật, `r020` sót 9/13, chủ yếu là các ô tô nhỏ khoảng 15–30 px xếp thành hàng ở đường chân trời.

Khác biệt rõ nhất giữa hai miền là **mật độ và kích thước vật thể**. Ảnh CARLA (xem `results/thu1_batch.jpg`) thường chỉ có 1–2 vật thể to đứng giữa đường, nhiều cảnh đêm, mưa, sương, và có xe buýt không gán nhãn. Ảnh thật là đường phố ban ngày nắng gắt, bóng cây đậm, nhiều ô tô nhỏ đỗ chồng lên nhau dọc lề. Model synth_only vì vậy chưa từng thấy ô tô nhỏ che khuất nhau nên bỏ sót cả cụm.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt giữ `iterations` 400, `imgsz` 480, `freeze` 10, seed 0 và 30 ảnh thật lặp 1 lần. Ảnh synthetic được lấy ngẫu nhiên theo seed từ 448 ảnh, không lọc ngày/đêm/mưa/sương và không dùng `synth.exclude`, để đo riêng tác động của số lượng. Danh sách ảnh của từng lượt nằm trong `datasets/<tên>/train.txt`.

| Lượt | Thay đổi so với lượt trước | AP50 thật | car | person | Recall | Precision |
|---|---|---:|---:|---:|---:|---:|
| real_only | 30 ảnh thật | 47.4 | 60.1 | 34.7 | 48.9 | 78.4 |
| thu1 | + 200 ảnh synthetic | 60.8 | 67.3 | 54.3 | 55.3 | 80.4 |
| thu2 | synthetic 200 → 100 | 61.6 | 69.3 | 54.0 | 58.9 | 79.0 |
| thu3 | + `fliplr` 0.5 (đơn giản) | 62.7 | 67.5 | 57.9 | 57.4 | 86.2 |
| thu4 | + dán người vào bản sao ảnh thật (nâng cao) | **70.7** | 67.5 | 73.9 | 61.7 | 76.3 |
| thu5 | thu3 + đổi màu ảnh synth kiểu `hist` (nâng cao) | 65.8 | 66.0 | 65.6 | 57.4 | 77.1 |

**thu1.** Giả thuyết: 30 ảnh thật quá ít, thêm 200 ảnh mô phỏng sẽ cho thêm mẫu person và car. Kết quả tăng 13.4 điểm so với `real_only`, trong đó person tăng mạnh nhất (34.7 → 54.3) vì 30 ảnh train thật chỉ có 12 người. Quyết định: thử ít synthetic hơn để xem 200 ảnh có làm model lệch sang miền mô phỏng không.

**thu2.** Giảm còn 100 ảnh synthetic. AP50 61.6, gần như bằng `thu1` (+0.8, nằm trong mức dao động khi chỉ có 24 ảnh test). Recall tăng 55.3 → 58.9. Tôi giữ mức 100 cho các lượt sau vì tỉ lệ ảnh thật trong mỗi batch cao hơn (30/130 thay vì 30/230) mà không kém hơn.

**thu3 (augmentation đơn giản).** Giả thuyết: cảnh đường gần đối xứng trái phải, lật ngang 50% sẽ tăng đa dạng vị trí mà box không sai. AP50 tăng nhẹ lên 62.7, precision tăng rõ 79.0 → 86.2. Trong `results/thu3_batch.jpg`, các ảnh thật `r059` và `r046` sau biến đổi vẫn có box ôm sát từng ô tô trong dãy xe đỗ, không có box bị lệch. Quyết định: giữ `fliplr` và chuyển sang xử lý điểm yếu person.

**thu4 (augmentation nâng cao, dán vật thể).** Giả thuyết: person là lớp yếu vì ảnh train thật có quá ít người, nên dán 0–3 người cắt từ simulator vào một bản sao của mỗi ảnh thật (`copies` 1, `paste_person` 3, `apply_to` real, thêm 30 ảnh). Tổng cộng 28 người được dán vào 17/30 bản sao (13 bản sao không có người nào). AP50 person nhảy từ 57.9 lên 73.9, AP50 chung lên 70.7 (+8.0 so với `thu3`), car giữ nguyên 67.5. Trong `results/thu4_augmented.jpg`, ở ảnh đầu (`r045_c1`) một người cao khoảng 75 px đứng giữa làn đường: box ôm sát người, nhưng người dán sáng và rõ hơn người thật ở cùng khoảng cách, và không có bóng đổ như cảnh nắng xung quanh. Ở ảnh thứ ba có một người nhỏ dán cạnh vạch qua đường, trông hợp cảnh hơn. Ở ảnh thứ hai không thấy người nào được dán. Cái giá là precision giảm 86.2 → 76.3: model báo person nhiều hơn, kể cả vài chỗ không có người.

**thu5 (augmentation nâng cao, đổi phong cách).** Giả thuyết: gap phần lớn do màu và ánh sáng, nên dùng histogram matching chuyển màu ảnh synthetic theo ảnh train thật (`style` hist, `apply_to` synth, thêm 100 bản sao). So với `thu3`, AP50 tăng 3.1 (person 57.9 → 65.6) nhưng vẫn thấp hơn `thu4` 4.9 điểm. Trong `results/thu5_augmented.jpg`, ảnh xe buýt ban ngày đổi màu khá tự nhiên, nhưng ảnh sương mù và ảnh đêm mưa sau khi mượn màu ảnh nắng bị nhiễu hạt, mặt đường lóa và bầu trời ám xanh. Nhiều bản sao không còn giống ảnh thật hay ảnh mô phỏng. Quyết định: không chọn `thu5`. Nếu thử tiếp, nên chỉ áp `hist` cho ảnh synthetic ban ngày (`night` 0, `fog` 0) rồi kết hợp với dán người của `thu4`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.4 | 60.1 | 34.7 | 48.9 | 78.4 | 74.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.9 | 51.1 | 42.7 | 36.2 | 92.7 | 100.0 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 70.7 | 67.5 | 73.9 | 61.7 | 76.3 | 100.0 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 65.8 | 66.0 | 65.6 | 57.4 | 77.1 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 62.7 | 67.5 | 57.9 | 57.4 | 86.2 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.6 | 69.3 | 54.0 | 58.9 | 79.0 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.8 | 67.3 | 54.3 | 55.3 | 80.4 | 100.0 |

Cấu hình đã chọn: **thu4**, gồm 30 ảnh thật, 100 ảnh synthetic, lật ngang 0.5 và một bản sao mỗi ảnh thật có dán 0–3 người từ simulator. AP50 trên 24 ảnh thật là 70.7, **cao hơn `real_only` 23.3 điểm** (47.4 → 70.7). Phần tăng đến từ hai bước: trộn synthetic tăng khoảng 14 điểm, và dán người tăng thêm 8 điểm, gần như toàn bộ ở lớp person (34.7 → 73.9). Lớp car chỉ tăng 7.4 điểm và đứng yên khoảng 67 từ `thu1` trở đi, nên ô tô nhỏ đỗ thành dãy như `r028` vẫn là điểm yếu còn lại.

Giới hạn của bằng chứng: tôi dùng chính 24 ảnh `test_real` vừa để so vừa để chọn cấu hình, nên con số 70.7 bị lạc quan. Cấu hình được chọn vì nó hợp với 24 ảnh này, và trên tập chấm riêng mức tăng có thể nhỏ hơn. Tập test chỉ có 32 người, nên chỉ cần tìm thêm hoặc sót 2–3 người là AP50 person đổi vài điểm. Chênh lệch nhỏ như `thu2` so với `thu1` (+0.8) hay `thu3` so với `thu2` (+1.1) không đủ để kết luận. Mỗi lượt chỉ chạy một seed, và các lượt chạy trên hai thiết bị khác nhau (T4 và CPU), nên kết quả còn dao động theo cách lấy mẫu và huấn luyện. Muốn chắc hơn cần chạy lại `thu4` và `real_only` với vài seed và đo trên một tập ảnh thật chưa dùng để chọn.
