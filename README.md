# distcolor-lab — Tô màu (Δ+1) phân tán với truyền thông gần tuyến tính

Mô phỏng chính xác quy mô nhỏ (thư viện chuẩn Python, `Fraction`) cho bài
toán trong abstract arXiv:2612.37184, *Fast Distributed (Δ+1)-Coloring
with Near-Linear Total Communication* (Magnús M. Halldórsson, Amirhossein
Janfaza, nộp 22/12/2026). Chỉ abstract được đọc, nên mô hình dưới đây là
**tái dựng tường minh**, không phải tái lập thuật toán hay các cận của
bài báo (Õ(n) bit tổng, O(log* n) vòng khi Δ ≥ log^(2+δ) n, miền đóng góp
Δ ≥ C★log⁵ n — khẳng định tác giả công bố, chưa tái lập).

## Mô hình tái dựng

- Đồ thị n đỉnh, bậc tối đa Δ, bảng màu Δ+1 màu, mô hình CONGEST
  (tin nhắn O(log n) bit trên mỗi cạnh mỗi vòng), biến thể KT₁ (đỉnh biết
  ID hàng xóm từ đầu) + ngẫu nhiên chia sẻ (shared randomness).
- Mỗi đỉnh lấy mẫu một danh sách màu (palette sparsification): hoặc cố
  định L màu, hoặc mỗi màu độc lập với xác suất q. Chỉ các cạnh mà hai
  danh sách **giao nhau** mới cần liên lạc trong các lượt thử màu.
- Cụm gần-clique (almost-clique) trồng sẵn: cụm dày thiếu cạnh nội bộ
  với xác suất `missing_p`, cạnh chéo thưa `cross_p`. Phân rã tham lam
  theo hàng xóm chung + sàn mật độ nội bộ; trưởng cụm học toàn bộ danh
  sách thành viên; thành viên không kề trưởng cụm cần relay hai bước
  phân biệt (ghép cặp hai phía chính xác).
- Kế toán bit: baseline liên lạc mọi cạnh 2m·log n; bản lấy mẫu
  2|E_giao|·log n; danh sách thành viên của trưởng cụm Σ|C|·log n; mốc
  gần tuyến tính n·log n.

## Công cụ

- `list_coloring_dsatur`: tô màu danh sách chính xác (DSATUR B&B), đối
  chiếu oracle vét cạn `list_coloring_bruteforce`.
- `clique_lists_colorable`: trên K_n, tô màu danh sách = ghép cặp hoàn
  hảo đỉnh–màu (Kuhn); `clique_list_success_exact` liệt kê toàn bộ bộ
  danh sách cho xác suất chính xác dạng `Fraction`.
- `color_trials`: thử màu phân tán không điều phối (mỗi vòng chọn màu
  ngẫu nhiên trong danh sách, giữ nếu không hàng xóm nào trùng).
- `parallel_greedy_rounds`: greedy song song theo ưu tiên ngẫu nhiên.
- `decompose_almost_cliques`, `relay_matching`,
  `communication_accounting`, `shared_random_list` (danh sách xác định
  từ (seed, ID) — hàng xóm tự tính lại tại chỗ, 0 bit).

## Phát hiện chính (số đo của lab, không phải của bài báo)

- **Ngưỡng danh sách trên clique nằm ở L ≈ ln n**: xác suất chính xác
  K₅, L=2 là 369/625 = 0,59, L=3 là 4737/5000 = 0,95; Monte Carlo
  ngưỡng 50% tại L ≈ 3,1 (K₁₆), 3,9 (K₃₂), 4,6 (K₆₄), 5,2 (K₁₂₈),
  5,9 (K₂₅₆) so ln n = 2,77/3,47/4,16/4,85/5,55 — luôn cao hơn ln n
  khoảng 0,4–0,5, và L = 2 ln n đã cho xác suất ≈ 1. Danh sách cỡ
  log Δ là đủ về mặt tồn tại, đúng tinh thần palette sparsification.
- **Cạnh giao nhau thưa đúng công thức**: danh sách Bernoulli với
  E|L| = c·ln n trên K_n, tỉ lệ cạnh giao nhau khớp
  1 − (1 − q²)^n tới 3 chữ số thập phân, và bậc giao nhau trung bình
  ≈ (c ln n)² (K₅₁₂, c=1: 37,5 đo được so 38,9 dự đoán) — tổng cạnh
  phải liên lạc là Θ(n log² n) thay vì Θ(nΔ), nhưng hằng số c phải trả
  giá bậc hai: c=2 tốn gấp ~3,6 lần c=1 ở K₅₁₂ trong khi ngưỡng tồn
  tại đã qua ở c ≈ 1,1. Điểm ngọt nằm sát ngưỡng, không phải danh sách
  dài cho chắc.
- **Tồn tại ≠ động học thử màu**: trên K₆₄/K₁₂₈ với L = 1,5–3 ln n,
  tô màu danh sách tồn tại 44–50/50 lần nhưng thử màu không điều phối
  **kẹt 50/50 lần mọi cấu hình**, kể cả c=3: các đỉnh tô sớm chiếm hết
  màu trong danh sách của một đỉnh chưa tô. Đây là chỗ điều phối
  (trưởng cụm, ghép cặp, lịch trình theo cụm) là chi tiết chịu lực,
  không phải độ dài danh sách.
- **Vòng (rounds) tách bạch theo cấu trúc**: greedy song song theo ưu
  tiên tốn đúng n vòng trên clique (chuỗi ưu tiên tăng dài nhất) nhưng
  chỉ ~5,3 vòng trên chu trình 256 đỉnh; thử màu toàn bảng màu nhanh
  trên K₃₂,₃₂ (8,1 vòng) nhưng chậm trên clique 64 (~104 vòng, đuôi
  274). Không cơ chế ngây thơ nào đạt O(log* n) trên mọi họ đồ thị.
- **Phân rã almost-clique sạch khi cụm đủ dày, vỡ vụn khi thiếu cạnh
  nhiều**: miss=0,05–0,2 khôi phục đúng các cụm trồng (purity 1,000,
  tối đa 21/256 đỉnh không gán ở miss=0,2); miss=0,4 cụm 32 vỡ thành
  15 mảnh 8–19 đỉnh và 64 đỉnh không gán. Bẫy giả: một phía của K₂₀,₂₀
  chia sẻ toàn bộ hàng xóm nhưng mật độ nội bộ 0 — sàn mật độ loại đúng
  (0 cụm), phân rã chỉ theo hàng xóm chung sẽ nhận nhầm.
- **Relay phân biệt tồn tại tới miss ≈ 0,3**: cụm 32 đỉnh, hệ relay hai
  bước phân biệt cho trưởng cụm tồn tại 50/50 lần ở miss ≤ 0,2,
  49–50/50 ở 0,3, nhưng chỉ 27/50 ở miss=0,5 khi trung bình 15,2/32
  thành viên cần relay — định tuyến hai bước qua relay phân biệt là
  ràng buộc thật, không tự động có.
- **Kế toán bit (n=1024, cụm trồng, L=1,5 ln Δ)**: baseline mọi cạnh
  phình 15×→243× mốc n·log n khi Δ đi 20→252; bản lấy mẫu chỉ
  12×→56× (≈ L², polylog — đúng phần Õ che giấu); danh sách thành viên
  của trưởng cụm ≈ 0,99× mốc ở mọi Δ; còn nếu ngẫu nhiên là riêng tư
  (private) và mỗi đỉnh phải gửi danh sách trên mọi cạnh kề trước khi
  biết cạnh nào giao nhau, chi phí 76×→1946× mốc — **ngẫu nhiên chia
  sẻ + KT₁ là thứ biến việc kiểm tra giao nhau thành tính toán tại
  chỗ 0 bit**, và đó là một nửa của kết quả gần tuyến tính.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 25 test
python3 benchmarks/bench.py                # 8 bảng đo, seed cố định
```

## English summary

Small-scale exact reconstruction of the mechanisms in the abstract of
arXiv:2612.37184 (distributed (Δ+1)-coloring with near-linear total
communication): sampled color lists, communication restricted to
intersecting-list edges, almost-clique decomposition, leader membership
lists, distinct two-hop relays, and CONGEST bit accounting. Findings:
the clique list-colorability threshold sits at L ≈ ln n + 0.45;
intersecting degree averages ≈ (c ln n)² for E|L| = c ln n, so c should
sit just above threshold; uncoordinated color trials get stuck 50/50
even at c=3 although list colorings exist — coordination, not list
length, is load-bearing; decomposition is pure for missing-edge rates
≤ 0.2 and shatters at 0.4, with a density floor rejecting the
K_{d,d} false-cluster trap; distinct relays exist up to miss ≈ 0.3;
and shared randomness + KT₁ is what makes intersection checks free
(private list sharing costs 76–1946× the n log n reference).
