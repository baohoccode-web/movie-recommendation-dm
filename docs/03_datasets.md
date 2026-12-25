# Dữ liệu nghiên cứu

MovieLens 1M là bộ dữ liệu chính thức của release. Thông tin MovieLens 20M bên dưới được giữ để tham khảo cho hướng mở rộng đã hoãn; pipeline hiện tại không tải hoặc xử lý 20M.

## Nguồn dữ liệu
- MovieLens 1M: https://grouplens.org/datasets/movielens/1m/
- README: https://files.grouplens.org/datasets/movielens/ml-1m-README.txt
- ZIP nguồn chính thức: https://files.grouplens.org/datasets/movielens/ml-1m.zip
- MovieLens 20M: https://grouplens.org/datasets/movielens/20m/
- README: https://files.grouplens.org/datasets/movielens/ml-20m-README.html
- ZIP: https://files.grouplens.org/datasets/movielens/ml-20m.zip

| | 1M | 20M |
|---|---|---|
| Rating | 1,000,209 | 20,000,263 |
| User | 6,040 | 138,493 |
| Phim | khoảng 3,900 catalog; số rated đo lại | 27,278 |
| Rating scale | 1–5 integer | 0.5–5 bước 0.5 |
| Metadata | title, genres, user demographics | title, genres, tags, tag genome; không có demographics |
| Lý do | ổn định, local, benchmark | kiểm tra scalability |

Số liệu trong bảng trên theo documentation. Kết quả kiểm tra local MovieLens 1M được ghi riêng ở D01 bên dưới. Lịch sử rating phản ánh hành vi đánh giá, không cung cấp nhật ký xem phim.
## Raw và schema
1M ratings.dat: UserID::MovieID::Rating::Timestamp; movies.dat: MovieID::Title::Genres; users.dat: UserID::Gender::Age::Occupation::Zip-code. Parser delimiter nhiều ký tự, thử latin-1 cho movies.dat, bảo toàn ID, timestamp UTC.
20M CSV headers: userId,movieId,rating,timestamp; movieId,title,genres. Normalize sang schema chung. Tag không dùng trong primary comparison; nếu dùng phải fit train-only, ghi rõ extra-feature setting.
## Data governance
Đọc license trước khi tải/dùng. Không phát tán raw/repack dataset hoặc demographics. Lưu raw local bất biến và SHA256, URL, thời điểm tải, version parser. Chỉ chia sẻ script, schema, manifest/checksum, kết quả tổng hợp; không công bố ZIP dataset/challenge data. Dùng synthetic fixtures. Giữ zip-code ngoài model/demo. Không merge user/item ID 1M và 20M hay chuyển train/test giữa datasets.

## D01 — Tải và xác minh MovieLens 1M

### Nguồn và điều khoản sử dụng

Đã đọc [trang chính thức](https://grouplens.org/datasets/movielens/1m/) và [README GroupLens](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). Dataset được phép dùng cho nghiên cứu, phải ghi nhận nguồn trong công bố. Cần xin phép riêng để phân phối lại dữ liệu hoặc dùng cho mục đích thương mại. Tránh hàm ý GroupLens hay University of Minnesota bảo chứng kết quả. GroupLens cũng lưu ý metadata do người dùng cung cấp hoặc nhập thủ công có thể thiếu chính xác.

README xác nhận 1.000.209 ratings, 6.040 users, xấp xỉ 3.900 phim, user ID 1–6040, movie ID 1–3952, rating nguyên 1–5, ít nhất 20 ratings/user và timestamp Unix tính bằng giây. ID có thể có khoảng trống. Genres phân cách bằng `|`, zip-code là chuỗi (cần bảo toàn số 0 đầu). Trích dẫn Harper, F. M. và Konstan, J. A. (2015), *The MovieLens Datasets: History and Context*, ACM TiiS, 5(4), Article 19, [DOI](https://doi.org/10.1145/2827872).

### Chạy local (Windows/Linux)

Từ thư mục gốc repository, sau khi đọc điều khoản sử dụng:

```bash
uv sync --group dev
uv run python -m movie_rec.data
uv run python -m movie_rec.data
uv run pytest tests/unit/test_data_acquisition.py tests/unit/test_ranking.py
uv run ruff check .
```

Lần đầu CLI tải và xác minh. Lần thứ hai dùng lại manifest, đối chiếu checksum và chạy validation trên dữ liệu có sẵn. Nếu không dùng uv, cài package bằng `python -m pip install -e ".[dev]"` trong môi trường riêng rồi dùng `python -m movie_rec.data`. Có thể truyền `--project-root <repo>` khi chạy từ thư mục khác.

Final review D02 bổ sung đối chiếu SHA-256 của từng source member trong ZIP chính thức với các file raw đã giải nén ngay cả khi manifest local đã được tính lại. Kiểm tra chỉ đọc và xác nhận source files hiện tại trùng archive. Xem [protocol readiness](../reports/d02_protocol_readiness.md).

Nếu gặp lỗi chứng chỉ TLS trên Windows, kiểm tra CA bundle đáng tin cậy. Trên máy kiểm tra, cấu hình CA bundle của pip trong phiên PowerShell đã giải quyết được lỗi chứng chỉ:

```powershell
$d01CaBundle = python -c "import pip._vendor.certifi as c; print(c.where())"
$env:SSL_CERT_FILE = $d01CaBundle
uv run python -m movie_rec.data
```

Chỉ dùng bundle từ bản pip đáng tin cậy đã cài. Nếu tải bị gián đoạn, CLI trả mã lỗi và dọn staging; chạy lại lệnh. Nếu raw directory đã tồn tại nhưng thiếu manifest/file, checksum lệch hoặc validation thất bại, CLI bảo toàn thư mục. TV1 kiểm tra và chuyển toàn bộ thư mục lỗi sang vị trí backup local trước khi tải lại. Lỗi validation khi tải mới có báo cáo tổng hợp trong stderr; lưu lại phục vụ điều tra.

```text
data/raw/ml1m/
  ml-1m.zip       # archive gốc
  ratings.dat
  movies.dat
  users.dat
  README          # README trong archive
  manifest.json   # phiên bản d01-v1, checksum, kích thước, counts, validation
```

`movie_rec.data.__main__` đọc `configs/datasets/ml1m.json` qua `acquisition.py`. Module download ghi vào thư mục staging cùng filesystem, so khớp MD5 do GroupLens công bố, kiểm tra danh sách chính xác các member ZIP, từ chối path traversal, link và member trùng tên, rồi giải nén bằng tên đích cố định. `validation.py` đọc từng dòng, kiểm tra kiểu, miền giá trị, encoding, primary key, duplicate và foreign key. Các tập ID và cặp user-item cho phép kiểm tra tính duy nhất và toàn vẹn mà không cần thay đổi raw hoặc tạo ma trận dense. Chỉ sau khi kiểm tra đạt mới ghi SHA-256, thống kê vào manifest và đổi tên staging thành raw directory. MD5 là đối chiếu checksum phát hành, SHA-256 dùng để nhận diện và kiểm tra tính toàn vẹn của bản local.

### Kết quả kiểm tra local

Download hoàn tất lúc `2026-12-18T18:22:24.687265+00:00` (19/12 giờ Việt Nam), Python 3.12.16 trên Windows, revision nền `6dd28b1`, công cụ D01 chưa commit. Kết quả bên dưới đo trực tiếp từ các file tải về.

| Kiểm tra | Kết quả local |
|---|---:|
| Ratings / cặp user-item duy nhất | 1.000.209 / 1.000.209 |
| Users catalog / users có rating | 6.040 / 6.040 |
| Phim trong catalog / phim có rating | 3.883 / 3.706 |
| Phim trong catalog chưa có rating | 177 |
| Ratings tối thiểu mỗi user | 20 |
| Rating min–max | 1–5, nguyên |
| Timestamp min–max (Unix giây UTC) | 956703932–1046454590 (25/04/2000–28/02/2003) |
| Missing file / missing field / sai schema, kiểu | 0 |
| Duplicate record / primary key / user-item pair | 0 |
| Foreign key sai / rating ngoài miền / timestamp sai | 0 |
| ID ngoài miền / genre, demographic, occupation sai miền | 0 |
| Ký tự điều khiển hoặc lỗi ASCII trong ratings/users | 0 |
| Dòng movies.dat không phải UTF-8 hợp lệ | 50 |

`ratings.dat` và `users.dat` đọc được bằng ASCII. `movies.dat` đọc bằng Latin-1, có 50 dòng chứa byte non-ASCII và cả 50 không giải mã được bằng UTF-8. Chọn Latin-1 theo đặc tả dự án cho D01; cần review dấu tiếng nước ngoài khi triển khai parser D02. Timestamp được kiểm tra dưới dạng số nguyên dương trong miền thời gian Unix đến năm 9999 và min/max được ghi để kiểm tra tính hợp lý của giai đoạn phát hành. Validation kiểm tra tính cấu trúc và miền giá trị, chưa xác thực độ chính xác thực tế của title, genre, demographics hay zip-code. Không có lỗi validation chặn D01; 177 phim chưa rating là khác biệt catalog và interaction cần xử lý ở contract D02.

| File | Bytes | SHA-256 |
|---|---:|---|
| ml-1m.zip | 5.917.549 | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` |
| ratings.dat | 24.594.131 | `506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f` |
| movies.dat | 171.308 | `0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9` |
| users.dat | 134.368 | `1dc3a95300cb19f7c10e027daf29b8cdf1d908dab65b5edfb45950aa389a10a3` |
| README | 5.577 | `2d5ddce86ccbd247207456165827b4b9ddf27282bca93807d4c763e28414f133` |

MD5 archive khớp [checksum chính thức](https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5) `c4d9eecfca2ab87c1945afe126590906`. Manifest local không lưu bản ghi rating, ID riêng lẻ hoặc demographics; `issues` rỗng nghĩa là không phát hiện lỗi theo các check đã mô tả.

Kiểm chứng trên Windows: 38/38 tests đạt (33 tests D01 với fixture tổng hợp, 5 tests ranking có sẵn), Ruff đạt, scaffold smoke đạt; lần chạy D01 thứ hai dùng lại manifest và đạt validation. Đối chiếu độc lập bằng `Get-FileHash -Algorithm SHA256` cho cả năm file khớp bảng trên. `git check-ignore` xác nhận raw files và manifest nằm trong thư mục bị Git bỏ qua. Chưa chạy trên Linux.

### Bàn giao và review trước D02

- TV1: xác minh checksum và điều khoản; review schema/encoding và cách báo lỗi. Khóa contract parse/duplicate policy, positive threshold và timestamp ties sau EDA theo quyết định nhóm.
- TV2: tái lập source manifest, review catalog 3.883 phim so với 3.706 rated items, thống nhất eligible catalog train và candidate/metric contract sau D02.
- TV3: tái lập source manifest, review ID không liên tục và chính sách mapping train-only/unknown IDs. D02 sẽ bàn giao index maps, split fixture và fingerprint.
- Nhóm cần xác nhận global temporal cutoffs, warm eligibility, cold cohort và xử lý duplicate theo docs/05_data_pipeline.md và docs/06_evaluation.md trước khi khóa protocol. D01 bảo toàn dữ liệu gốc và không thực hiện split, EDA chuyên sâu, training hay tải 20M.

**Ghi nhận AI và kiểm chứng:** AI hỗ trợ thiết kế downloader/manifest, code, synthetic fixtures, kiểm tra license và chạy smoke test. TV1 cần tự đọc điều khoản, đối chiếu SHA-256 local với bảng trên, review cách đếm duplicate/foreign key trên các fixture và xác nhận kết quả kiểm tra. TV2/TV3 review độc lập trước khi PM phê duyệt PR. Chưa có xác nhận của con người hay kết quả benchmark model.

## D03 normalized schema (ml1m-prepared-v1)

| Table | Columns |
|---|---|
| ratings | `user_id:int64`, `item_id:int64`, `rating:float32` (original integer value 1–5 preserved), `timestamp:int64` Unix seconds UTC; `user_index:int64`, `item_index:int64`, `unknown_user:bool`, `unknown_item:bool` |
| movies | `item_id:int`, `title:str` decoded from Latin-1 and saved UTF-8, `genres:list[str]` split at `|` |
| users | `user_id:int64` only; demographics excluded from prepared features |

Normalized rating arrays are sorted chronologically by timestamp, then raw user/item IDs within ties. All valid source rows are accounted for; duplicate and invalid raw rows are rejected by D01/D03 instead of silently dropping them. Unknown index `-1` applies only to IDs absent from train. Full metadata is local in `catalog/`; model metadata is filtered to train catalog in mapping order. For full artifact schema/loader, see [D03 pipeline](05_data_pipeline.md).
