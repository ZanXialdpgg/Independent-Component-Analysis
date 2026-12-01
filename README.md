# ICA – Independent Component Analysis

Project triển khai ICA dựa trên **mục 9.3.4 – Summary of ICA** trong tài liệu *Independent Component Analysis.pdf* (trang 429–430). Thuật toán sử dụng kurtosis làm contrast function.

## 1. Mục tiêu

Cho `m` nguồn tín hiệu độc lập được ghi nhận bởi `m` bộ thu. Ta chỉ quan sát các tín hiệu hỗn hợp và cần ước lượng lại các nguồn ban đầu.

Mô hình trộn tuyến tính:

\[
X = SA^T
\]

- `S`: ma trận nguồn, kích thước `(n_samples, m)`.
- `A`: ma trận trộn khả nghịch, kích thước `(m, m)`.
- `X`: dữ liệu quan sát, kích thước `(n_samples, m)`.

**Quy ước dữ liệu trong project:** mỗi hàng là một thời điểm/quan sát; mỗi cột là một microphone hoặc một nguồn.

## 2. Thuật toán theo mục 9.3.4

Cho dữ liệu quan sát `X` có kích thước `(n_samples, m)`, ICA trong project thực hiện đúng 5 bước sau.

### Bước 1 — Centering

Tại `ica/core.py`, hàm `center(X)` tính trung bình của từng cột quan sát:

\[
\boldsymbol{\mu}=\frac1n\sum_{i=1}^{n}X_i,\qquad X_c=X-\boldsymbol{\mu}.
\]

Sau bước này, mỗi cột của `X_c` có trung bình gần bằng 0. `ICA.fit(X)` lưu vector `mean_` để `transform(X_mới)` có thể center dữ liệu mới bằng đúng trung bình của tập huấn luyện.

Thực hiện:

```python
Xc, mean = center(X)
```

Kiểm tra nhanh:

```python
print(Xc.mean(axis=0))  # các giá trị nên gần 0
```

### Bước 2 — Whitening

Hàm `whiten(Xc, eps=1e-10)` tính covariance mẫu theo quy ước hàng:

\[
C=\frac1n X_c^T X_c.
\]

Sau đó project khai triển:

1. Phân tích trị riêng: `C = Q D Q^T`, bằng `np.linalg.eigh`.
2. Sắp xếp trị riêng giảm dần và đổi thứ tự các cột tương ứng trong `Q`.
3. Kiểm tra trị riêng nhỏ nhất `> eps`; nếu không, dữ liệu rank-deficient và ICA dừng với `ValueError`.
4. Tính ma trận làm trắng:
   \[
   Y=X_cQD^{-1/2}.
   \]

Kết quả thỏa mãn `cov(Y) ≈ I`. Ma trận `Y` luôn có cùng kích thước `(n_samples, m)`.

```python
Y, Q, eigenvalues = whiten(Xc)
print(Y.T @ Y / Y.shape[0])  # nên gần ma trận đơn vị
```

Các thuộc tính quan trọng sau `model.fit(X)`:

- `model.mean_`: trung bình từng cột của tập huấn luyện.
- `model.Q_`: ma trận vector riêng của covariance.
- `model.eigenvalues_`: trị riêng giảm dần.
- `model.whitened_`: dữ liệu đã center và whitening.

### Bước 3 — Tính kurtosis và contrast

Hàm `kurtosis(Z)` tính excess kurtosis cho từng cột:

\[
\kappa_j=\frac1n\sum_{i=1}^{n}z_{ij}^{4}-3.
\]

Giá trị `κ = 0` là chuẩn tham chiếu của phân phối Gaussian. Hàm `contrast(Z)` tối đa hóa tổng độ lệch tuyệt đối:

\[
K(Z)=\sum_{j=1}^{m}|\kappa_j|.
\]

Lý do dùng giá trị tuyệt đối là tiến trình không yêu cầu biết trước mỗi nguồn có kurtosis dương hay âm.

```python
from ica import kurtosis, contrast

print(kurtosis(Y))
print(contrast(Y))
```

### Bước 4 — Tối ưu ma trận trực giao

Sau whitening, bài toán còn lại là tìm ma trận trực giao `V` sao cho:

\[
V^=\arg\max_V K(YV^T).
\]

Hai luồng tối ưu được triển khai trong `ICA`:

#### Với 2 nguồn

- Biểu diễn `V` bằng một phép quay 2 chiều:

\[
V(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{bmatrix}.
\]

- `theta` được quét trên `[0, 2π)` với số điểm `grid_size`.
- Điểm cho contrast lớn nhất được chọn làm `V_`.
- Mặc định `grid_size=4096`; tăng giá trị này làm quét chính xác hơn nhưng tốn thời gian hơn.

#### Với hơn 2 nguồn

- Tạo `m(m-1)/2` tham số góc.
- Chuyển tham số thành ma trận phản đối xứng `A`, với `A[j, i] = -A[i, j]`.
- Tính `V = V0 @ expm(A)`, trong đó `expm(A)` là ma trận quay trực giao.
- Mỗi lần khởi tạo `V0` là một ma trận trực giao ngẫu nhiên hợp lệ.
- Hàm mục tiêu được tối thiểu hóa là `-contrast(Y @ V.T)` bằng phương pháp Powell của SciPy.
- Lặp `n_restarts` lần và giữ nghiệm có contrast lớn nhất.

Các tham số liên quan:

- `n_restarts=12`: số lần khởi tạo ngẫu nhiên.
- `random_state=42`: seed để tái lập kết quả.
- `max_iter=1500`: giới hạn iteration cho mỗi lần tối ưu `m > 2`.
- `eps=1e-10`: ngưỡng phát hiện covariance suy biến.

### Bước 5 — Tạo unmixing matrix và khôi phục nguồn

Sau khi tìm được `V`, project ghép whitening và phép quay lại thành ma trận unmixing:

\[
W=VD^{-1/2}Q^T,\qquad
\widehat S=X_cW^T.
\]

Trong code:

```python
D_inv_sqrt = np.diag(1.0 / np.sqrt(model.eigenvalues_))
model.W_ = model.V_ @ D_inv_sqrt @ model.Q_.T
model.sources_ = Xc @ model.W_.T
```

Các thuộc tính kết quả:

- `model.W_`: ma trận unmixing kích thước `(m, m)`.
- `model.V_`: ma trận trực giao sau bước tối ưu.
- `model.sources_`: nguồn ước lượng từ dữ liệu huấn luyện.
- `model.kurtosis_`: excess kurtosis của từng thành phần ước lượng.
- `model.objective_`: giá trị contrast `K` lớn nhất.

### Luồng thực thi trong `ICA.fit_transform`

```python
model = ICA(...).fit(X)
# tương đương:
# Shat = model.fit(X).sources_

Shat = model.fit_transform(X)
```

Thứ tự trong code thực hiện là:

1. Kiểm tra `X` là mảng 2 chiều, toàn bộ phần tử hữu hạn và có ít nhất 2 cột.
2. Kiểm tra số quan sát lớn hơn số features.
3. Tính `mean_` và `Xc`.
4. Gọi `whiten(Xc)`, lưu `Y`, `Q_`, `eigenvalues_`.
5. Với `m == 2`, gọi quét góc `_fit_two_sources`; với `m > 2`, gọi tối ưu nhiều restart `_fit_general`.
6. Tạo `W_` và `sources_`.
7. Tính lại `kurtosis_` và lưu `objective_`.

Trong bài toán >2 nguồn, kết quả là nghiệm tốt nhất trong các restart chứ không chắc chắn là nghiệm toàn cục.

## 3. Cấu trúc thư mục

```text
ica_project/
├── ica/
│   ├── __init__.py
│   ├── core.py
│   └── simulation.py
├── examples/
│   ├── demo_2_sources.py
│   └── demo_3_sources.py
├── tests/
│   └── test_ica.py
├── requirements.txt
└── README.md
```

## 4. Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Cài dependencies:

```bash
pip install -r requirements.txt
```

## 5. Chạy demo

Demo 2 nguồn:

```bash
python examples/demo_2_sources.py
```

Demo 3 nguồn:

```bash
python examples/demo_3_sources.py
```

Mỗi demo hiển thị ba hàng biểu đồ:
- Nguồn ban đầu.
- Các tín hiệu hỗn hợp quan sát được.
- Các thành phần ICA ước lượng.

Demo 3 nguồn còn in ma trận tương quan giữa nguồn thật và nguồn ước lượng.

## 6. Chạy kiểm thử

Từ thư mục gốc:

```bash
pytest -v
```

Các test bao gồm:
- Centering đưa trung bình các cột về 0.
- Whitening tạo covariance gần ma trận đơn vị.
- Tính excess kurtosis và contrast.
- Fit ICA với 2 nguồn.
- Fit ICA với 3 nguồn và transform dữ liệu mới.
- Phát hiện dữ liệu suy biến/rank-deficient.
- Kiểm tra đầu vào không hợp lệ.

## 7. Sử dụng trong chương trình khác

```python
from ica import ICA, generate_sources, mix_sources

S = generate_sources(n_samples=5000, n_sources=3)
X, A = mix_sources(S)

model = ICA(n_restarts=20, random_state=42)
S_estimated = model.fit_transform(X)

print(model.W_)
print(model.kurtosis_)
print(model.objective_)
```

### Chuẩn bị dữ liệu của bạn

Ma trận đầu vào phải tuân theo quy ước:

- Mỗi hàng là một thời điểm hoặc một quan sát.
- Mỗi cột là một microphone, sensor hoặc tín hiệu quan sát.
- Số quan sát phải lớn hơn số cột: `X.shape[0] > X.shape[1]`.
- Mỗi cột phải có dữ liệu hữu hạn, không chứa `NaN` hoặc `Inf`.
- Covariance phải khả nghịch; các cột không được phụ thuộc tuyến tính.
- Phiên bản hiện tại yêu cầu số nguồn bằng số bộ thu và chỉ hỗ trợ `m >= 2`.

Ví dụ với dữ liệu CSV:

```python
import pandas as pd
from ica import ICA

# file.csv chứa đúng các cột là các tín hiệu quan sát
X = pd.read_csv("file.csv").to_numpy(dtype=float)

model = ICA(
    n_restarts=20,
    random_state=42,
    max_iter=1500,
).fit(X)

S_estimated = model.sources_
print("Ma trận unmixing W:\n", model.W_)
print("Excess kurtosis:\n", model.kurtosis_)
print("Contrast tối đa:\n", model.objective_)
```

Sau khi fit, dữ liệu mới có thể được transform bằng:

```python
X_new = pd.read_csv("new_data.csv").to_numpy(dtype=float)
S_new = model.transform(X_new)
```

Hàm `transform` chỉ thay dữ liệu center bằng `model.mean_` đã lưu từ tập huấn luyện, sau đó nhân với `model.W_.T`; nó không chạy lại whitening hoặc tối ưu.

### Các tham số và thuộc tính của API

| Thành phần | Vai trò |
|---|---|
| `ICA(grid_size=...)` | Chọn độ mịn quét góc cho trường hợp 2 nguồn |
| `ICA(n_restarts=...)` | Chọn số lần khởi tạo cho trường hợp nhiều nguồn |
| `ICA(random_state=...)` | Giữ seed khởi tạo ổn định qua các lần chạy |
| `ICA(max_iter=...)` | Giới hạn iteration của tối ưu Powell |
| `model.fit(X)` | Fit và lưu toàn bộ trung gian trong model |
| `model.transform(X)` | Áp dụng `W_` đã fit lên dữ liệu mới |
| `model.fit_transform(X)` | Fit rồi trả `model.sources_` |
| `model.get_params_summary()` | Trả tóm tắt số nguồn, objective, kurtosis và `W_` |
| `center(X)` | Trả `(X_centered, column_means)` |
| `whiten(X_centered)` | Trả `(Y, Q, eigenvalues)` |
| `kurtosis(Z)` | Trả excess kurtosis theo từng cột |
| `contrast(Z)` | Trả tổng giá trị tuyệt đối của kurtosis |

## 8. Đánh giá kết quả và giới hạn

### Permutation, sign và scale

ICA không khôi phục duy nhất thứ tự, dấu hoặc biên độ của từng nguồn. Vì vậy, không nên so sánh trực tiếp từng cột `S` và `S_estimated`. Khi đánh giá mô phỏng, cần ghép cặp thành phần bằng tương quan tuyệt đối (ví dụ thuật toán Hungarian), sau đó xét dấu/scale.

Ví dụ căn chỉnh 3 nguồn dựa trên tương quan tuyệt đối:

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

corr = np.corrcoef(S.T, S_estimated.T)[:S.shape[1], S.shape[1]:]
rows, cols = linear_sum_assignment(-np.abs(corr))

aligned = np.zeros_like(S_estimated)
for source_idx, estimate_idx in zip(rows, cols):
    sign = np.sign(corr[source_idx, estimate_idx])
    if sign == 0:
        sign = 1.0
    aligned[:, source_idx] = sign * S_estimated[:, estimate_idx]

print(np.round(np.abs(corr[rows, cols]), 3))
```

Sau khi ghép cặp, dùng `np.corrcoef(S[:, j], aligned[:, j])[0, 1]` để đo độ tương quan từng nguồn. Với scale nguyên thủy không thể xác định, nên chuẩn hóa từng thành phần trước khi vẽ hoặc đo sai số hình dạng.

### Giới hạn của contrast dựa trên kurtosis

- Các nguồn không-Gaussian là điều kiện quan trọng để contrast tạo ra tín hiệu phân tách.
- Kurtosis nhạy với outlier, thiếu hoặc nhiễu mẫu có thể làm objective lệch.
- Gaussian source có kurtosis lý thuyết bằng 0; dữ liệu có phân bố gần Gaussian có thể phân tách kém.
- Với nhiều nguồn, Powell và restart ngẫu nhiên có thể hội tụ vào nghiệm cục bộ.
- ICA giả định hỗn hợp tuyến tính, không đổi và khả nghịch.
- Không thể khôi phục thứ tự hoặc scale từ hỗn hợp do tính không xác định của ICA.

Các giả định và giới hạn chính:
- Số bộ thu bằng số nguồn trong phiên bản này.
- Ma trận trộn tuyến tính, không đổi theo thời gian và khả nghịch.
- Các nguồn cần độc lập và không-Gaussian để kurtosis có thể cung cấp tín hiệu phân tách hữu ích.
- Thuật toán dùng kurtosis nên có thể nhạy với outlier và có thể hội tụ vào nghiệm cục bộ.
- Không thể tách đáng tin cậy nếu các cột dữ liệu phụ thuộc tuyến tính hoặc covariance suy biến.

## 9. Liên hệ với tài liệu

- **9.3.1–9.3.2:** cơ sở centering, whitening và giảm bài toán về ma trận trực giao.
- **9.3.3:** contrast function dựa trên kurtosis, công thức (9.39)–(9.43).
- **9.3.4:** quy trình ICA gồm 5 bước, trang 429–430.
- **9.3.5:** ứng dụng ICA cho tách ảnh, minh họa cách chuyển ảnh thành vector dữ liệu.

Project này tập trung triển khai quy trình tóm tắt ở 9.3.4 và kiểm chứng bằng dữ liệu mô phỏng.

## 10. Lỗi thường gặp và cách xử lý

### `rank-deficient or nearly dependent`

Nguyên nhân phổ biến:

- Hai hoặc nhiều cột quan sát là tổ hợp tuyến tính của nhau.
- Dữ liệu đầu vào bị nhân bản.
- Nhiễu hoặc làm tròn số làm covariance gần suy biến.

Thử kiểm tra:

```python
import numpy as np

print("Điều kiện covariance:", np.linalg.cond(np.cov(X, rowvar=False)))
print("Thứ hạng X:", np.linalg.matrix_rank(X - X.mean(axis=0)))
```

Giữ đủ số quan sát độc lập, loại cột trùng lặp hoặc giảm chiều bằng phương pháp khác trước khi gọi ICA.

### Kết quả không ổn định giữa các lần chạy

- Chọn `random_state` cố định.
- Tăng `n_restarts` đối với trường hợp `m > 2`.
- Kiểm tra outlier bằng histogram hoặc scatter plot.
- Chạy với số mẫu đủ lớn; mô phỏng mặc định dùng ít nhất 3000–6000 mẫu.

### Tương quan ước lượng thấp

- Kiểm tra dữ liệu có thực sự là trộn tuyến tính không đổi hay không.
- Kiểm tra phân phối nguồn; phân phối gần Gaussian khó phân tách bằng kurtosis.
- Loại nhiễu, outlier hoặc chuẩn hóa đơn vị nếu các sensor có thang đo không tương xứng.
- Khi đối chiếu, luôn ghép cặp permutation và xét giá trị tương quan tuyệt đối thay vì thứ tự cột.
