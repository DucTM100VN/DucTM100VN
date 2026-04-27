# Đề xuất detector TinyML cho DCASE 2026 Task 2

## Detector đề xuất: **QMAD-TR** (Quantile-MAD Tail Ratio)

Detector này cực gọn và **khác hoàn toàn** các hướng đã fail trước đó:
- không transition sketch,
- không count surprise sketch,
- không tiny-stats Mahalanobis,
- không HDC signed random projection.

## Ý tưởng
1. Dùng log-mel frame-level từ pipeline hiện có.
2. Fit trên normal train:
   - theo từng mel band, ước lượng `median` và `MAD`.
3. Với test frame:
   - tính robust z-score `z = |x - median| / (1.4826 * MAD + eps)`.
4. Chỉ giữ phần vượt ngưỡng tail: `max(z-threshold, 0)`.
5. Thêm điều kiện **persistence** (phải kéo dài >= `min_persist` frame).
6. Lấy trung bình **top-k band** để ra frame score.
7. Smooth theo thời gian và lấy percentile cao (vd 95th) làm clip score.

## Vì sao kỳ vọng vượt random (nhẹ)
- Random không khai thác cấu trúc tín hiệu.
- QMAD-TR bắt được 2 pattern thường gặp trong anomaly máy:
  - lệch phổ cục bộ (theo band),
  - kéo dài trong thời gian (persistence).
- Đây là bias tối thiểu nhưng hữu ích để vượt random control một chút.

## Khả năng chạy môi trường hạn chế
- File `tinyml_detector_qmad.py` đã được viết **pure Python**, không phụ thuộc thư viện ngoài.
- Có thể chạy sanity check trực tiếp bằng `python tinyml_detector_qmad.py`.

## Hyperparameter khởi tạo
- `z_threshold = 2.5`
- `min_persist = 4`
- `topk_bands = 8`
- `smooth_win = 5`
- `clip percentile = 95`

Grid tune nhỏ, nhanh:
- `z_threshold ∈ {2.3, 2.5, 2.7}`
- `min_persist ∈ {3, 4, 5}`
- `topk_bands ∈ {6, 8, 10}`

## Tích hợp nhanh vào baseline
- Chỗ nào đang có `log_mel` theo frame cho mỗi clip, gọi:
  - `det.fit(normal_train_frames)`
  - `score = det.score_clip(test_clip_frames)`
- Dùng score này để A/B trực tiếp với random detector.

## Script đánh giá bước tiếp theo
- Đã thêm `evaluate_qmadtr.py` để chạy:
  - grid search nhỏ cho QMAD-TR,
  - so sánh random baseline theo nhiều seed,
  - báo cáo `AUC`, `pAUC@0.1`, và `Delta`.

Ví dụ smoke test:
```bash
python evaluate_qmadtr.py --synthetic
```

Ví dụ chạy dữ liệu thật:
```bash
python evaluate_qmadtr.py \
  --metadata metadata.csv \
  --data-root . \
  --train-split train \
  --eval-split test
```
