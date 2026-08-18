# BÁO CÁO KIỂM ĐỊNH KỸ THUẬT VÀ QUẢN TRỊ RỦI RO METIS

- **Ngày xuất báo cáo**: 2026-08-18 17:41:23
- **Môi trường thực thi**: Python 3.14.5 on Windows
- **Kết quả chung**: **8/8 Tests PASSED** (100% Đạt)

## 1. Kết quả Ước lượng Rủi ro & Phân bổ Pool (Bài toán A)

| Chỉ tiêu Nghiệp vụ | Giá trị (Tỷ VNĐ) | Ghi chú | 
| :--- | :---: | :--- |
| **UaR Tổng Hệ Thống (95%)** | `417.5` | Ngưỡng nhu cầu 95% số ngày không vượt |
| **ES Tổng Hệ Thống (95%)** | `581.6` | Bình quân nhu cầu trong 5% ngày xấu nhất |
| **Nguồn Lõi Cần Chuẩn Bị** | `438.3` | UaR x 1.05 |
| **Đệm Căng Thẳng (Buffer)** | `164.1` | ES - UaR |
| **Khuyến Nghị Nguồn Cần Cấp** | `581.6` | ES x Safety Factor |
| **Hạn Mức Hiện Có** | `253.0` | Tổng pool_limit hiện tại |
| **Dư Địa Vốn (Headroom)** | `-328.6` | Available - Recommended |

### Chi tiết phân bổ cho từng Pool

| Nhóm Pool | Hạn Mức Hiện Tại | UaR (95%) | ES (95%) | Đệm (Buffer) | Hiệu Chuẩn Bảo Giác | Tỷ Lệ Euler | Hạn Mức Khuyến Nghị |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **INST-02** | 35.0 | 40.1 | 45.5 | 5.4 | -1.56 | 5.4% | **31.1** |
| **RETAIL-03** | 65.0 | 77.5 | 102.7 | 25.1 | -33.25 | 12.0% | **69.9** |
| **RETAIL-07** | 48.0 | 56.5 | 62.8 | 6.3 | +2.06 | 6.8% | **39.8** |
| **VIP-01** | 60.0 | 70.9 | 229.8 | 159.0 | -180.27 | 69.2% | **402.5** |
| **VIP-02** | 45.0 | 50.1 | 58.0 | 7.9 | -6.54 | 6.6% | **38.3** |

## 2. Kết quả Mô phỏng Engine Kiểm soát Intraday (Bài toán B)

| Chỉ tiêu Mô phỏng | Giá trị | Ý nghĩa Nghiệp vụ |
| :--- | :---: | :--- |
| **Tổng số lệnh xử lý** | `2000` | Số lệnh giả lập trong luồng băng lệnh |
| **Số lệnh từ chối** | `1938` | Lệnh bị chặn bởi 5 tầng kiểm soát |
| **Tỷ lệ từ chối (%)** | `96.90%` | Tỷ lệ chặn lệnh trong phiên |
| **Chỉ số tập trung HHI** | `0.0454` | Đo mức độ dồn cục dư nợ tài khoản |
| **Số ý định gốc tái dựng** | `2000` | Ý định vay thật sau khi gộp lệnh chẻ |
| **Số tài khoản nghi lách trần** | `0` | Tài khoản bị cảnh báo chia lệnh lách trần |

## 3. Bảng Kiểm định 8 Bất biến Toán học & Rò rỉ Dữ liệu

| Mã Test | Tên Bài Kiểm Định | Kết Quả | Chi Tiết Nghiệm Thu |
| :--- | :--- | :---: | :--- |
| **INV-A1** | ES >= UaR với mọi nhóm | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **INV-A2** | Tổng tỷ lệ Euler allocation == 1.000 +/- 1e-9 | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **INV-A3** | Tính dưới cộng Subadditivity: UaR(Tổng) <= sum(UaR) | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **INV-A4** | Tính nhất quán Coherence: ES(Tổng) <= sum(ES) | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **INV-A5** | Tính tái lập Bit-exact Content Hash SHA-256 | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **INV-A6** | Tính đơn điệu của phân vị theo mức tin cậy q | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **GOLDEN** | Kiểm tra Bộ số vàng (Golden Dataset) | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
| **LEAKAGE** | Kiểm định hoán vị nhãn chống rò rỉ dữ liệu | `PASSED [OK]` | Khớp đúng lý thuyết toán học |
