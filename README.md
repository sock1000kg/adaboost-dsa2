# adaboost

Chạy thử nghiệm đối chứng thuật toán Full AdaBoost (Freund & Schapire, 1997) với Simplified AdaBoost trong bài giảng Princeton COS 226 (Spring 2026) - Multiplicative Weights trên hai bộ dữ liệu công khai độc lập của UCI:

1. **Breast Cancer Wisconsin (Diagnostic)** (UCI ID 17 - 569 mẫu, 30 đặc trưng - chẩn đoán y tế).
2. **Spambase** (UCI ID 94 - 4.601 mẫu, 57 đặc trưng - lọc email spam).

> - **Mã nguồn thuật toán:** giữ nguyên `DecisionStump` và `Adaboost` từ repository [`patrickloeber/MLfromscratch`](https://github.com/patrickloeber/MLfromscratch) (MIT License, tệp `mlfromscratch/adaboost.py`). Chỉ ghi thêm thuộc tính chẩn đoán (`round_errors_`, `final_weights_`) mà không thay đổi hành vi.
> - **Dữ liệu:** tải trực tiếp từ UCI Machine Learning Repository: [Breast Cancer Wisconsin (Diagnostic) - ID 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) và [Spambase - ID 94](https://archive.ics.uci.edu/dataset/94/spambase).
> - **Báo cáo:** [`report/Bao_Cao_AdaBoost.docx`](report/Bao_Cao_AdaBoost.docx)
---

## Hướng dẫn cài đặt và chạy

### 1. Yêu cầu
- Python **3.10+** (đã chạy trên Python **3.12.3**).

### 2. Tạo môi trường ảo và cài thư viện

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Chạy kiểm thử đơn vị (Unit Tests)

```bash
python -m pytest -v
```

### 4. Chạy thí nghiệm và sinh lại kết quả

```bash
python -m src.run_experiment
```

Kết quả được lưu tại `results/metrics.csv`, `results/accuracy_vs_T.png`, và `results/metrics_comparison.png`.

### 5. Cấu hình

Mọi tham số thí nghiệm đều đặt ở đầu file `src/run_experiment.py`:

- **`RANDOM_STATE`** (`42`) và **`TEST_SIZE`** (`0.2`): seed chia dữ liệu giữa train/test (42) và tỉ lệ tập test (20%).
- **`DATASET_SPECS`**: danh sách bộ dữ liệu, các mốc **`t_values`** (số vòng `T`), và giới hạn trục **`ylim`** của biểu đồ.
- **`MODEL_SPECS`**: danh sách mô hình chạy đối chứng, nhãn ngắn và màu vẽ.

Để thêm một bộ dữ liệu CSV nhị phân mới, đặt file vào `data/` rồi thêm 1 mục `DatasetSpec` vào `DATASET_SPECS`:

```python
DatasetSpec(
    key="ten_dataset",
    title="Tên hiển thị (số mẫu, số đặc trưng)",
    path=DATA_DIR / "ten_file.csv",
    target_col="cot_nhan",
    positive_value=1,         # giá trị được map thành +1, còn lại thành -1
    drop_cols=("id",),        # các cột bỏ qua nếu có
    t_values=(1, 5, 10, 20),
    ylim=(70.0, 100.0),
)
```
