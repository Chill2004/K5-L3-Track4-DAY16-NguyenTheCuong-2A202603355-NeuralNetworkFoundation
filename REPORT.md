# Báo cáo Day 16 · Buổi 1 Track 4

**Mã số** 2A202603355 · **Seed** 1079011071

## 0. Kết quả

Bản đã lưu đạt **92,14% val** với `seed_offset=0`. Nhật ký có **36 lượt**: 35 lượt ban đầu (gồm một lượt `final` chạy nhầm cấu hình C) và lượt `final` chạy lại với cấu hình I. `submission/predictions.csv` (12 630 dự đoán trên `test_images.npz`) được sinh từ chính `model.pt` này.

## 1. Vì sao A học kém?

Loss bước 0 là **3,76**, khớp mức \(\ln(43)\), nên độ lớn loss lúc khởi tạo hợp lý. Sau 200 bước trên 16 ảnh, loss của A còn **1,6375**, trong khi bật chuẩn hoá kéo loss xuống **0,0155**. Cùng vòng huấn luyện học thuộc được tập nhỏ sau chuẩn hoá, nên A có vẻ tối ưu chậm vì thang đo đầu vào. Std từng cột của HOG là **0,047–0,205**, còn các cột màu là **0,186–0,275**. B chỉ bật chuẩn hoá, tính mean/std trên train, và val tăng từ **44,19% lên 88,29%**.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)

Cột "Hiện tượng" theo kết luận của `L.viz.diagnose`.

| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng (underfit / overfit / phân kỳ / ổn) | Vì sao |
|---|---|---|---|---|---|---|
| A | Khởi điểm | Cấu hình A | 50 | 44,19 | Underfit | Train 50,53%, val 44,19%, hai đường loss còn đang giảm sau 10 epoch. Đầu vào chưa chuẩn hoá nên SGD học chậm (xem mục 1). |
| B | A | `normalize` False → True | 86 | 88,29 | Ổn | Các đặc trưng về cùng thang đo nên học nhanh hơn: val tăng 44,19 → 88,29%. |
| C | B | `momentum` 0 → 0,9 | 90 | 91,19 | Ổn | Momentum giúp SGD giảm loss nhanh hơn: val tăng 2,90 điểm, train đạt 100%. |
| D | C | `lr` 0,01 → 1e-4 | 50 | 51,52 | Underfit | Bước cập nhật quá nhỏ: sau 10 epoch train mới 59,6%, val loss vẫn ở mức 2,05. |
| D | C | `lr` 0,01 → 1e-3 | 88 | 88,24 | Ổn | Học chậm hơn C, sau 10 epoch val loss vẫn đang giảm (0,456). |
| D | C | `lr` 0,01 (giữ nguyên) | 90 | 91,19 | Ổn | Cùng cấu hình C, kết quả trùng C. |
| D | C | `lr` 0,01 → 0,1 | 50 | 83,98 | Overfit | Bước cập nhật lớn: val loss tăng từ 0,79 lên 6,85, train − val = 13,5 điểm, gradient lớn nhất 5,38. |
| D | C | `lr` 0,01 → 0,5 | 20 | 2,33 | Phân kỳ, gradient nổ | Loss thành NaN, gradient lớn nhất 4,01·10¹⁸. |
| E | C | `optimizer` sgd (giữ nguyên) | 91 | 91,19 | Ổn | Cùng cấu hình C. |
| E | C | `optimizer` sgd → adam | 86 | 86,90 | Overfit | Adam chia gradient cho căn bậc hai trung bình bình phương của nó, nên mỗi trọng số bước một lượng cỡ lr bất kể gradient lớn hay nhỏ. Với lr 0,01 (mức hợp cho SGD, Adam thường dùng cỡ 1e-3), bước đi quá lớn: gradient lớn nhất 12 so với 1,97 của SGD, train − val = 12,4 điểm. Lr 0,01 là của SGD, chưa dò lại cho Adam. |
| E | C | `optimizer` sgd → adamw | 86 | 86,90 | Overfit | AdamW chỉ khác Adam ở cách áp weight decay (tách khỏi gradient). Weight decay = 0 nên hai thuật toán cập nhật y hệt nhau, kết quả trùng Adam đến từng chữ số. |
| E | C | `optimizer` sgd → rmsprop | 80 | 86,69 | Overfit, gradient nổ | Cũng chuẩn hoá bước theo độ lớn gradient như Adam, nhưng không có hiệu chỉnh độ lệch ở các bước đầu. labkit còn truyền `momentum` 0,9 của C vào RMSprop, nên bước càng lớn: gradient lớn nhất 144 (`diagnose` báo nổ), train − val = 12,3 điểm. Mạng vẫn không phân kỳ hẳn nên val còn 86,69%. |
| F | C | `batch_size` 128 → 16 | 91 | 89,74 | Ổn | Nhiều bước cập nhật hơn nhưng gradient nhiễu hơn (lớn nhất 6,52), val thấp hơn C 1,45 điểm. |
| F | C | `batch_size` 128 (giữ nguyên) | 91 | 91,19 | Ổn | Cùng cấu hình C. |
| F | C | `batch_size` 128 → 1024 | 80 | 88,89 | Ổn | Ít bước cập nhật mỗi epoch nên học chậm hơn: train 98,13%. |
| F-lr | F (batch 1024) | `lr` 0,01 (giữ nguyên) | 80 | 88,89 | Ổn | Cùng cấu hình F-1024. |
| F-lr | F (batch 1024) | `lr` 0,01 → 1e-3 | 55 | 54,70 | Underfit | LR nhỏ và ít bước mỗi epoch: train chỉ 63,6%. |
| F-lr | F (batch 1024) | `lr` 0,01 → 1e-4 | 20 | 14,13 | Underfit | Bước cập nhật rất nhỏ: train chỉ 17,6%. |
| G | C | `hidden` (128,) → (256,) | 91 | 91,27 | Ổn | Mạng rộng gấp đôi chỉ tăng 0,08 điểm. Dung lượng không phải giới hạn chính. |
| H | G | `epochs` 10 → 20 | 91 | 91,52 | Ổn | Val tăng 0,25 điểm. Train đã đạt 100%. |
| M | C | `hidden` (256,)×6, ReLU | 80 | 80,67 | Overfit | Train 98,03%, val 80,67%. Val loss tăng lại từ 0,99 (epoch 5) lên 1,14. |
| M | M-ReLU | `activation` relu → tanh | 75 | 86,28 | Overfit | Gradient ổn (tỉ số 3,6) nhưng train − val = 13,7 điểm. |
| M | M-ReLU | `activation` relu → sigmoid | 20 | 5,43 | Không học được, gradient biến mất | Gradient lớp đầu / lớp cuối = 6,24·10⁻⁵. Val loss đứng yên ở 3,57, val gần mức đoán lớp đông nhất (5,4%). |
| M | M-sigmoid 6 lớp | `hidden` 6 lớp → 1 lớp | 80 | 91,78 | Ổn | Gradient chỉ đi qua một lớp sigmoid (tỉ số 1,37) nên học bình thường. |
| I | C | `dropout` 0 → 0,2 | 91 | 91,52 | Ổn | Khoảng cách train − val giảm từ 8,8 xuống 8,5 điểm. |
| I | C | `dropout` 0 → 0,4 | 89 | 91,91 | Ổn | Train − val = 8,1 điểm. |
| I | C | `dropout` 0 → 0,5 | 88 | 92,14 | Ổn | Train − val = 7,8 điểm, là khoảng cách nhỏ nhất trong nhóm I. |
| J | C | `weight_decay` 0 → 1e-4 | 91 | 91,11 | Ổn | Weight decay phạt trọng số lớn, nhưng 1e-4 quá nhẹ so với gradient của loss nên gần như không đổi gì. Chênh −0,08 điểm nằm trong khoảng dao động theo seed của C (90,90–91,29, rộng 0,39 điểm). |
| J | C | `weight_decay` 0 → 5e-4 | 93 | 91,21 | Ổn | Chênh +0,02 điểm, nằm trong khoảng seed 0,39 điểm, nên không kết luận được là tốt hơn. Train vẫn 100%, train − val 8,8 điểm như C: mức phạt chưa đủ để giảm overfit. |
| J | C | `weight_decay` 0 → 1e-3 | 91 | 91,24 | Ổn | Chênh +0,05 điểm, vẫn trong khoảng seed. Train vẫn 100%, khoảng cách train − val không đổi. Weight decay ở mức này chưa tác động rõ; dropout (I) giảm khoảng cách hiệu quả hơn. |
| K | C | `scheduler` None → cosine | 90 | 90,85 | Ổn | LR giảm dần về 0 làm các bước cuối nhỏ, mạng chốt lại ở điểm đang có. Với C, val đã bão hoà từ khoảng epoch 5 (90,8–91,2%), nên lịch LR không còn chỗ để cải thiện. Chênh −0,34 điểm vẫn trong khoảng seed. |
| K | C | `scheduler` None → onecycle | 89 | 90,93 | Ổn | LR tăng lên đỉnh rồi giảm, thường giúp khi huấn luyện lâu hoặc lr ban đầu chưa tốt. Ở đây C đã có lr phù hợp và chỉ 10 epoch, nên không có lợi thêm. Chênh −0,26 điểm nằm trong khoảng seed. |
| L | C | `input_noise` 0 → 0,05 | 92 | 91,11 | Ổn | Nhiễu 0,05 trên đặc trưng đã chuẩn hoá (std = 1) quá nhỏ để làm khó mạng: train vẫn 100%, val loss trùng C (0,290 so với 0,291). Chênh −0,08 điểm nằm trong khoảng seed. |
| X | C | `weight_decay` 0 → 5e-4 | 92 | 91,21 | Ổn | Ghi chú dự đoán nói giữ nhiễu của L, nhưng cấu hình thực tế không có nhiễu, nên lượt này trùng J-5e-4. |
| final (lần 1) | C | Chạy lại cấu hình C, `seed_offset=0` | 92 | 91,19 | Ổn | Ô `final` vẫn để `BEST = rC.config`, trong khi dự đoán viết cho mốc I, nên lượt này chạy nhầm cấu hình C. |
| final (lần 2) | I (dropout 0,5) | Chạy lại cấu hình I, `seed_offset=0` | 92 | 92,14 | Ổn | Cùng cấu hình và seed nên trùng lượt I (92,14%). Train − val = 7,8 điểm. Đây là bản đã lưu. |

**Lượt bất ngờ nhất là D (lr = 0.1).** Mình đoán 50% vì nghĩ bước cập nhật lớn dễ làm loss dao động. Mạng vẫn đạt **83,98%**, cao hơn dự đoán **33,98 điểm** nhưng thấp hơn C. Tới LR 0,5, lượt chạy phân kỳ và val còn 2,33%.

### 2b. Ba hình trình chiếu

- **A · Underfit.** Train 50,53%, val 44,19%, hai đường loss còn giảm. Chuẩn hoá ở B giúp val lên 88,29%.
- **M-ReLU · Overfit.** Train loss tiếp tục giảm, còn val loss tăng từ khoảng 0,99 ở epoch 5 lên 1,14 ở cuối lượt. Mình sẽ thử dừng sớm theo val loss.
- **M-Sigmoid · Gradient biến mất.** Gradient lớp đầu nhỏ hơn lớp cuối nhiều bậc và val chỉ đạt 5,43%. Giảm từ sáu lớp xuống một lớp đưa val lên 91,78%.

## 3. Cấu hình cuối

Bản đã lưu dùng **MLP 128 nơ-ron ẩn, ReLU**, chuẩn hoá đầu vào, **SGD, LR 0,01, momentum 0,9, batch 128, 10 epoch, dropout 0,5**. Đây là cấu hình C cộng dropout 0,5 (lượt I tốt nhất), đạt **92,14% val**.

- **Chuẩn hoá và momentum:** cải thiện kết quả qua A → B → C.
- **LR 0,01 và batch 128:** cho val cao nhất trong các mức đã thử với C làm mốc.
- **Dropout 0,5:** cho val cao nhất trong nhóm I và khoảng cách train − val nhỏ nhất (7,8 điểm).
- **Các thành phần còn lại:** weight decay, nhiễu và label smoothing bằng 0, lịch LR tắt, Nesterov tắt.

Lần chạy `final` đầu tiên dùng nhầm cấu hình C (91,19%) vì ô `final` chưa đổi `BEST`. Mình đã sửa ô đó và chạy lại với cấu hình I.

- **Ba lượt tốt nhất:** I với dropout 0,5 (**92,14%**), I với dropout 0,4 (**91,91%**), M-sigmoid một lớp (**91,78%**).
- **Ba lượt thấp nhất:** D với LR 0,5 (**2,33%**), M-sigmoid sáu lớp (**5,43%**), F-lr với batch 1024 và LR `1e-4` (**14,13%**).

Với bản đã lưu, accuracy val là **92,14%** và macro-F1 là **89,58%**. Lớp yếu nhất là **Roundabout mandatory** (lớp 40: F1 **0,06**, recall **0,03**). Lớp yếu thứ hai là **đi thẳng hoặc rẽ trái** (lớp 37: F1 **0,29**, recall **0,17**). Biển STOP (lớp 14) có precision và recall đều **1,00**.

Hai lớp yếu có hai kiểu lỗi khác nhau:

- **Lớp 37 nhầm dồn vào một lớp.** 25/30 ảnh val bị đoán thành **Ahead only** (lớp 35). Hai biển đều có mũi tên đi thẳng và chỉ khác nhánh rẽ trái, một chi tiết nhỏ ở ảnh 32×32. Lớp 35 cũng có nhiều ảnh train hơn (690 so với 120), nên khi không chắc, mô hình nghiêng về lớp đông.
- **Lớp 40 nhầm rải ra nhiều lớp.** Chỉ 1/30 ảnh đúng. 29 ảnh sai rơi vào 10 lớp khác, nhiều nhất là Speed limit 120 (7), No passing (6), Speed limit 30 (4), Speed limit 80 (3) và No passing >3.5 t (3). Hầu hết đều là biển **tròn** có nhiều ảnh train hơn hẳn (840–1290 so với 210). Mô hình có vẻ chỉ nhận ra "biển tròn" mà không phân biệt được ba mũi tên vòng bên trong, rồi chọn một lớp tròn đông ảnh.

## 4. Điều mình chưa chắc

Ô xổ số seed cho thấy cấu hình C chỉ đổi seed đã dao động **90,90–91,29%** (rộng 0,39 điểm). Vì vậy chênh lệch 0,23 điểm giữa dropout 0,4 và 0,5 nằm trong mức nhiễu theo seed, và mình chưa chắc 0,5 thật sự tốt hơn 0,4. Mức tăng của dropout so với C (+0,95 điểm) lớn hơn khoảng seed, nên đáng tin hơn. Val cho biết kết quả trên split này. Mình chưa biết thứ hạng đó có giữ trên test hay với các seed khác.

Val được chia theo khối 30 ảnh liên tiếp của cùng một biển thật, nên 30 ảnh val của lớp 40 có thể chỉ là **một biển duy nhất**. Recall 0,03 có thể phản ánh điều kiện chụp của biển đó (tối, mờ, nghiêng) nhiều hơn là độ khó của cả lớp. Mình chưa xem trực tiếp các ảnh này để kiểm chứng.

## 5. Nếu có thêm 30 phút

Mình sẽ lấy lượt I với dropout 0,5 làm mốc, chỉ tăng số epoch từ 10 lên 20 và đoán **val khoảng 92,3%**. Dropout có thể làm mạng cần thêm thời gian học. Mình sẽ xem val loss có quay đầu tăng hay không.

