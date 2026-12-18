# Dataset decision
## Đã chốt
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

Số liệu trên là theo documentation; chưa chạy profiler. Không suy ra người xem là người đã xem phim.
## Raw và schema
1M ratings.dat: UserID::MovieID::Rating::Timestamp; movies.dat: MovieID::Title::Genres; users.dat: UserID::Gender::Age::Occupation::Zip-code. Parser delimiter nhiều ký tự, thử latin-1 cho movies.dat, bảo toàn ID, timestamp UTC.
20M CSV headers: userId,movieId,rating,timestamp; movieId,title,genres. Normalize sang schema chung. Tag không dùng trong primary comparison; nếu dùng phải fit train-only, ghi rõ extra-feature setting.
## Data governance
Đọc license trước khi tải/dùng. Không phát tán raw/repack dataset hoặc demographics. Lưu raw local bất biến và SHA256, URL, thời điểm tải, version parser. Chỉ chia sẻ script, schema, manifest/checksum, kết quả tổng hợp; không công bố ZIP dataset/challenge data. Dùng synthetic fixtures. Giữ zip-code ngoài model/demo. Không merge user/item ID 1M và 20M hay chuyển train/test giữa datasets.
