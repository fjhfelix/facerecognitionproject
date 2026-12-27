# 🧬 AURA Biometric Vision Studio v3.0

**Next-Generation Real-Time Face Recognition, 106-Landmark Anti-Spoofing, Active eKYC Challenge & 3D Head Pose Command Center**

---

## ✨ Điểm mới nổi bật trong phiên bản v3.0 (Major Revamp Highlights)

| Hạng mục | Phiên bản cũ (v2.0 - 1 năm trước) | Phiên bản mới (**AURA Studio v3.0**) |
| :--- | :--- | :--- |
| **Tăng tốc Phần cứng AI** | Khoá cứng `CPUExecutionProvider` cho mọi model (~59 ms/mặt, 7–8 FPS) | **Hybrid CoreML Neural Engine / CUDA + CPU**: Nhận diện 512-D chỉ **4.2 ms/mặt** (**nhanh gấp 14×**), tổng luồng đạt **30+ FPS** |
| **Trải nghiệm Giao diện Web** | 8 trang HTML rời rạc, 4 trang chỉ hiện thông báo *"Mở Terminal chạy lệnh Python"*, `app.js` rỗng | **100% Web SPA Glassmorphism** (Dark Obsidian & Light Studio), song ngữ tức thì **VI / EN**, hiệu ứng âm thanh sinh trắc **Web Audio API**, không cần dùng Terminal |
| **HUD Thị giác & Camera** | Khung chữ nhật `cv2.rectangle` cơ bản qua MJPEG mờ, dễ nghẽn | **Dual Camera**: **WebRTC 60fps + Retina `<canvas>` Vector Cyber-HUD** (khung ngắm góc, lưới 106 điểm mốc, vector mũi 3D mượt mà) + **Server MJPEG HUD** |
| **Chống giả mạo (Liveness)** | Chỉ so sánh lệch toạ độ > 1px (ảnh in cầm tay rung nhẹ vẫn báo `LIVE`, lỗi khi có ≥ 2 người) | **Đa tầng theo từng Track ID**: Biểu đồ chớp mắt **106-Landmark EAR**, chuyển động miệng **MAR/Smile**, phân tích **Texture/Glare** chống màn hình & **Thử thách eKYC 3 bước chủ động** |
| **Ước lượng Tư thế 3D (Pose)** | Chỉ tính lệch ngang 2D đơn giản (bị đảo trục Pitch/Yaw trong phân tích dataset) | **True 3D Pose (`1k3d68` + `solvePnP`)**: Đo chính xác **Yaw, Pitch, Roll (°)** + chấm điểm **Độ tập trung (Focus/Attention Score)** phục vụ coi thi |
| **Đăng ký & Quản lý Danh tính** | Phải tắt server, mở CLI chụp 80 ảnh, chạy `build_embeddings.py` chờ 30–60s, khởi động lại server | **Quét FaceID Đa góc 5 hướng trực tiếp trên Web** hoặc **Kéo-thả ảnh hàng loạt** — **Nạp nóng (Hot-Reload) Vector 512-D & Master Centroids trong 4 ms**, không cần khởi động lại |
| **Phòng Lab Ảnh AI (Mới)** | Không có | **1:N Group Photo Inspector** (phân tích ảnh tập thể, tuổi/giới tính, đăng ký nhanh người lạ 1 cú nhấp) & **1:1 Face Verification** (đối sánh 2 khuôn mặt) |
| **Cơ sở dữ liệu & Kiểm toán** | Mở/đóng SQLite đồng bộ ngay trong vòng lặp video gây giật khung hình | **SQLite WAL + Hàng đợi bất đồng bộ (0 ms độ trễ luồng video)**, lưu ảnh **Thumbnail khuôn mặt**, tìm kiếm/lọc trực tiếp & xuất CSV 1 chạm |

---

## 🏗️ Kiến trúc Thư mục (Project Architecture)

```text
facerecognitionproject-main/
├── app.py                        # Flask SPA & REST/Binary Vision API Server (Port 8080)
├── start_studio.sh               # Script khởi chạy nhanh 1 chạm (macOS / Linux)
├── requirements.txt              # Danh sách thư viện chuẩn hoá
│
├── core/                         # Lõi AI & Dữ liệu thế hệ mới (v3.0)
│   ├── engine.py                 # Hybrid CoreML/GPU Suite, Multi-Face Tracker & Identity Vault
│   ├── biometrics.py             # 106-Pt EAR/MAR, 3D Pose, Passive Texture Anti-Spoof & Active eKYC
│   ├── database.py               # Thread-safe SQLite WAL + Async Queue + Analytics Store
│   └── hud_renderer.py           # OpenCV Cyber-Biometric HUD Renderer
│
├── templates/
│   └── index.html                # Giao diện SPA hợp nhất (5 phân hệ tương tác)
├── static/
│   ├── css/style.css             # Hệ thống thiết kế Cyber-Obsidian Glassmorphism & Light Theme
│   └── js/app.js                 # Engine 60fps Retina Canvas HUD, WebRTC, Web Audio, i18n VI/EN
│
├── integrated_system.py          # Chế độ cửa sổ OpenCV Desktop (đã nâng cấp lõi CoreML & Cyber HUD)
├── build_embeddings.py           # CLI đồng bộ Vector 512-D & Master Centroids tăng tốc CoreML
├── dataset_pose_analyzer.py      # CLI phân tích phân bố 5 góc mặt 3D chuẩn xác
├── dataset_quality_cleaner.py    # CLI tự động lọc ảnh mờ, thiếu sáng & trùng lặp (>96.5%)
└── main_system.py                # Menu CLI tổng hợp (tích hợp tuỳ chọn mở Web Studio)
```

---

## 🚀 Hướng dẫn Khởi chạy Nhanh (Quick Start)

### Cách 1: Khởi chạy Giao diện Web Studio v3.0 (Khuyên dùng)

```bash
chmod +x start_studio.sh
./start_studio.sh
```
Hoặc chạy trực tiếp bằng Python:
```bash
python app.py
```
Sau đó mở trình duyệt tại: **`http://localhost:8080`**

> **Lưu ý:** Khác với phiên bản cũ, **AURA v3.0 khởi chạy ngay lập tức kể cả khi chưa có dữ liệu mẫu (`dataset/` trống)** — bạn có thể đăng ký khuôn mặt mới trực tiếp ngay trên giao diện Web!

### Cách 2: Chế độ Cửa sổ Desktop CLI

```bash
python integrated_system.py
```
*(Nhấn phím `m` để chuyển đổi giữa 3 chế độ hiển thị: `Cyber HUD` → `106-Mesh` → `Minimal`, nhấn `q` để thoát).*

---

## 🌟 5 Phân hệ Tương tác trên Giao diện Web

1. **🖥️ Giám sát Trực tiếp (`Live Command`)**:
   - Luồng WebRTC 60fps với khung ngắm sinh trắc học Retina, chuyển đổi linh hoạt giữa `Cyber HUD`, `106-Mesh` (vẽ 106 điểm mốc khuôn mặt) và `Minimal`.
   - Đồ thị sóng chớp mắt **EAR Waveform** thời gian thực, thông số góc nghiêng 3D (`Yaw`, `Pitch`), điểm tập trung (`Focus Score`), ước lượng **Tuổi & Giới tính**, và thanh trượt tinh chỉnh ngưỡng AI ngay lập tức.
2. **🛡️ Thử thách eKYC Chủ động (`Active eKYC`)**:
   - Tạo ngẫu nhiên chuỗi 3 thử thách vật lý (Chớp mắt, Quay trái, Quay phải, Mỉm cười, Gật đầu) kèm vòng tròn tiến độ chuẩn FaceID và âm báo xác thực để chống giả mạo tuyệt đối.
3. **📸 Đăng ký FaceID & Kho Danh tính (`FaceID Enroll & Vault`)**:
   - **Quét Tự động 5 góc**: Hướng dẫn người dùng xoay mặt qua 5 góc (`Thẳng`, `Trái`, `Phải`, `Ngẩng`, `Cúi`), tự động kiểm tra độ nét/ánh sáng và nạp nóng Vector 512 chiều ngay tức thì.
   - **Tải ảnh hàng loạt**: Kéo thả nhiều bức ảnh chân dung để tự động cắt mặt `256×256` và huấn luyện ngay.
   - Quản lý danh sách người dùng trực quan bằng thẻ Avatar (Đổi tên, Xoá, Đồng bộ lại Vector).
4. **🖼️ Phòng Lab Ảnh AI (`AI Photo Lab 1:N & 1:1`)**:
   - **1:N Inspector**: Tải ảnh cá nhân hoặc ảnh chụp tập thể để nhận diện tất cả mọi người, xem Top-3 độ khớp và đăng ký nóng khuôn mặt lạ chỉ với 1 cú nhấp chuột.
   - **1:1 Face Verification**: Đối sánh sinh trắc học giữa 2 bức ảnh bất kỳ với thước đo Cosine Similarity chính xác.
5. **📊 Trí tuệ Dữ liệu & Nhật ký Kiểm toán (`Dataset & Audit Logs`)**:
   - Quét phân bố 5 góc mặt 3D cho từng người, xem trước và dọn dẹp ảnh mờ/trùng lặp chỉ với 1 nút bấm.
   - Tìm kiếm lịch sử nhận diện kèm ảnh chụp khuôn mặt (Snapshot), lọc cảnh báo giả mạo (`FAKE`) và tải báo cáo `CSV`.

---

## ⚡ Thông số Hiệu năng Thực tế (Measured Benchmarks - Apple Silicon)

- **Trích xuất Vector 512-D (`w600k_r50` trên CoreML)**: `~4.2 ms / khuôn mặt` *(nhanh gấp 13.7× so với 58.8 ms trên CPU cũ)*
- **106 Điểm mốc Khuôn mặt (`2d106det` trên CoreML)**: `~0.96 ms / khuôn mặt` *(nhanh gấp 19.5×)*
- **Tư thế 3D 68 điểm (`1k3d68` trên CoreML)**: `~2.98 ms / khuôn mặt`
- **Dự đoán Tuổi & Giới tính (`genderage` trên CoreML)**: `~0.70 ms / khuôn mặt`
- **Luồng Khung hình HTTP E2E (`/api/frame`)**: `~31 ms/frame (~32 FPS)` kèm nội suy khung ngắm mượt **60 FPS** trên trình duyệt.
