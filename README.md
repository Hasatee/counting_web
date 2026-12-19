# Hệ Thống Nhận Diện & Đếm Ốc Tán Thông Minh (ESP32-S3 TinyML FOMO + Flask Dashboard)

Dự án đồ án tốt nghiệp: Hệ thống thị giác máy tính biên (Edge AI) thời gian thực sử dụng vi điều khiển **ESP32-S3** kết hợp mô hình học sâu **FOMO (Fast Objects, More Objects)** từ Edge Impulse để phát hiện, phân loại và đếm tự động hai loại linh kiện: **Ốc vít (Screws)** và **Đai ốc/Tán (Nuts)**. 

Dữ liệu hình ảnh và số lượng đếm được truyền không dây qua giao thức TCP tốc độ cao (20–30 FPS) về máy chủ trung tâm hiển thị qua giao diện Web Dashboard (Flask).

---

## 1. Yêu Cầu Phần Cứng & Sơ Đồ Đấu Nối

- **Vi điều khiển:** ESP32-S3-DevKitC-1 hoặc các module ESP32-S3 có **Octal SPI PSRAM 8MB** (ví dụ N8R8 hoặc N16R8: Flash 8MB/16MB, OPI PSRAM 8MB).
  > **Lưu ý quan trọng:** Mô hình FOMO Edge Impulse MobileNetV2 0.35 INT8 **256×256 RGB → lưới đầu ra 64×64** (FPN stride 4) kết hợp **2D Local-Maxima Peak NMS + Sub-pixel Centroid Refinement (độ mịn tọa độ 1 px tương đương 256×256)** để tách chính xác các con vít đặt song song sát nhau, cùng tăng tốc **ESP-NN S3 PIE SIMD + DRAM Scratchpad + Dual-Core Work-Stealing (Direct Task Notification) + Dual-Core DRAM ADD + Fast 2× Upsample + Softmax LUT** sử dụng Tensor Arena khoảng **~1.4 MB** và các bộ đệm ảnh 320×320 / 256×256 RGB565 & JPEG trong 8MB OPI PSRAM. Firmware tích hợp **Persistent Interpreter** cấp phát 1 lần duy nhất nhằm loại bỏ hoàn toàn nguy cơ phân mảnh bộ nhớ với ngưỡng độ trễ suy luận **< 1s** (thực tế `~530–590 ms`).
- **Cảm biến hình ảnh:** Camera **OV2640** (cấu hình HVGA 480×320 RGB565 trong PSRAM, cắt giữa center-crop ra chuẩn **320×320** nguyên bản tỉ lệ 1:1 cho Web Dashboard và thu phóng bilinear khử răng cưa sang **256×256 RGB** cho mô hình FOMO với ngưỡng độ trễ xử lý AI **< 1s**).
- **Màn hình hiển thị tại chỗ:** LCD I2C 1602 hoặc 2004 (giao tiếp qua I2C, địa chỉ mặc định `0x27`).
- **Cơ chế Reset:** 
  1. *Reset mềm từ xa:* Nhấn nút **"Reset Bộ Đếm"** trên Web Dashboard hoặc gửi yêu cầu tới API `/reset`. Máy chủ gửi gói ACK đồng bộ epoch để ESP32 xóa bộ đếm tức thời.
  2. *Reset cứng vi điều khiển:* Nhấn nút **EN** (Reset) tích hợp sẵn trên board ESP32-S3.

### Sơ đồ đấu chân ngoại vi (ESP32-S3 WROOM-1 / DevKitC-1):

#### 1. Màn hình LCD I2C 1602 / 2004:
| Chân LCD I2C | Chân ESP32-S3 | Ghi chú |
| :--- | :--- | :--- |
| **SDA** | **GPIO 14** | Đường truyền dữ liệu I2C |
| **SCL** | **GPIO 21** | Đường xung nhịp I2C (Không nối LED vào chân này) |
| **VCC** | **5V (VIN)** | Nguồn cấp màn hình LCD |
| **GND** | **GND** | Nối đất chung |

#### 2. Cảm biến Camera OV2640:
| Tín hiệu Camera | Chân ESP32-S3 | Tín hiệu Camera | Chân ESP32-S3 |
| :--- | :--- | :--- | :--- |
| **D0 (Y2)** | GPIO 11 | **D1 (Y3)** | GPIO 9 |
| **D2 (Y4)** | GPIO 8 | **D3 (Y5)** | GPIO 10 |
| **D4 (Y6)** | GPIO 12 | **D5 (Y7)** | GPIO 18 |
| **D6 (Y8)** | GPIO 17 | **D7 (Y9)** | GPIO 16 |
| **XCLK** | GPIO 15 | **PCLK** | GPIO 13 |
| **VSYNC** | GPIO 6 | **HREF** | GPIO 7 |
| **SIOD (SDA)**| GPIO 4 | **SIOC (SCL)**| GPIO 5 |
| **RESET** | -1 (Không dùng) | **PWDN** | -1 (Không dùng) |

---

## 2. Cài Đặt Môi Trường & Thư Viện

### 2.1. Cài đặt Python Backend
Yêu cầu Python 3.8 trở lên. Cài đặt các thư viện phụ thuộc bằng lệnh:
```bash
pip install -r requirements.txt
```
Danh sách phụ thuộc trong `requirements.txt`:
- `Flask>=3.0.0,<4.0.0`: Web server và REST API điều khiển.
- `Pillow>=10.0.0,<12.0.0`: Xử lý ảnh và tạo placeholder frame khi mất kết nối.

### 2.2. Biên dịch & Nạp Firmware ESP32-S3
Dự án được xây dựng bằng [PlatformIO](https://platformio.org/) với phiên bản nền tảng và thư viện được ghim cố định (`espressif32 @ 6.13.0`, `esp32-camera @ ~2.0.4`) nhằm đảm bảo khả năng tái lập bản dựng hoàn hảo. Bạn có thể dùng PlatformIO IDE (tiện ích mở rộng trên VS Code) hoặc PlatformIO Core CLI:
```bash
# Biên dịch firmware
pio run -e esp32-s3-devkitc-1

# Nạp vào board ESP32-S3 qua cổng COM
pio run -e esp32-s3-devkitc-1 -t upload
```

---

## 3. Cấu Hình Wi-Fi & Máy Chủ

Để bảo vệ thông tin mạng và tránh lộ mật khẩu khi chia sẻ mã nguồn lên GitHub:
1. Sao chép tệp mẫu `src/wifi_credentials.example.h` thành `src/wifi_credentials.h`:
   ```bash
   cp src/wifi_credentials.example.h src/wifi_credentials.h
   ```
2. Mở tệp `src/wifi_credentials.h` và cập nhật thông tin mạng:
   ```cpp
   #define WIFI_SSID1 "Ten_Wifi_1"
   #define WIFI_PASS1 "MatKhau_Wifi_1"

   #define WIFI_SSID2 "Ten_Wifi_2"
   #define WIFI_PASS2 "MatKhau_Wifi_2"

   // (Tùy chọn) Địa chỉ IP cố định của Server khi router bật AP Isolation chặn UDP Broadcast:
   // #define DEFAULT_SERVER_HOST "192.168.1.100"
   ```
3. ESP32 sử dụng `WiFiMulti` để tự động dò tìm và kết nối tới điểm truy cập mạnh nhất trong danh sách.
4. Tệp `src/wifi_credentials.h` đã được đưa vào `.gitignore`, an toàn không bị commit vào git repository.

---

## 4. Giao Thức Truyền Dữ Liệu (TCP Stream Protocol v3)

Hệ thống sử dụng socket TCP nhị phân chuyên dụng (Port `5001`) để truyền luồng ảnh và trạng thái đếm với độ trễ thấp nhất.

### 4.1. Cấu trúc Header Gói Tin Protocol v3 (28 bytes)
Mỗi khung hình gửi từ ESP32-S3 bao gồm header 28 bytes cố định (`0xAA55AA56`), theo sau là dữ liệu ảnh JPEG:
```c
struct __attribute__((packed)) StreamPacketHeader {
    uint32_t magic;      // 0xAA55AA56 (Magic định danh Protocol v3) (4 bytes)
    uint16_t epoch;      // Epoch hiện tại (2 bytes)
    uint16_t cs;         // Số ốc trong frame hiện tại (Current Screws) (2 bytes)
    uint16_t cn;         // Số tán trong frame hiện tại (Current Nuts) (2 bytes)
    uint16_t fps;        // FPS * 10 (ví dụ 225 = 22.5 FPS) (2 bytes)
    uint16_t ai_time_ms; // Thời gian xử lý AI (ms) (2 bytes)
    uint16_t version;    // Phiên bản giao thức: 3 (2 bytes)
    uint32_t ts;         // Tổng số ốc tích lũy (Total Screws - uint32_t chống tràn) (4 bytes)
    uint32_t tn;         // Tổng số tán tích lũy (Total Nuts - uint32_t chống tràn) (4 bytes)
    uint32_t jpg_len;    // Độ dài dữ liệu JPEG đi kèm (4 bytes)
};
```
- Định dạng giải mã trong Python: `struct.unpack("<I6H3I", data)` (28 bytes).
- Trường `ts` và `tn` dùng `uint32_t` cho phép đếm vượt 65.535 sản phẩm mà không bị tràn bộ đếm.

### 4.2. Bảo Vệ Kết Nối & Xác Thực Thử Thách (Challenge-Response Device Authentication)
- **Cơ chế Thử thách - Phản hồi (Challenge-Response) bắt buộc:** Khi kết nối socket mở ra, máy chủ sinh chuỗi ngẫu nhiên `nonce` và gửi `CHALLENGE:<nonce>\n`. ESP32 tính toán mã băm mật mã `SHA-256(nonce + ":" + TCP_STREAM_TOKEN)` và phản hồi `AUTH:<hash>\n`.
  - Khóa bí mật **tuyệt đối không bao giờ bị truyền dạng văn bản thuần (plaintext)** trên mạng. Nếu máy chủ không gửi thử thách `CHALLENGE` hợp lệ, ESP32 sẽ lập tức từ chối kết nối và ngắt socket, không để lộ khóa bí mật cho các máy chủ giả mạo.
  - Phía máy chủ **chỉ chấp nhận chuỗi băm Challenge-Response**, từ chối mọi yêu cầu gửi token dạng rõ trực tiếp.
  - Ngăn chặn hoàn toàn việc nghe lén khóa (eavesdropping) hoặc tấn công phát lại (replay attack) vì mỗi phiên kết nối sử dụng một `nonce` ngẫu nhiên duy nhất.
- **Khóa Pre-Shared Key (PSK) & Phân định ranh giới bảo mật:**
  - Hệ thống tích hợp sẵn khóa PSK mặc định (`ESP32_AI_STREAM_PSK_DEFAULT_2026`) hỗ trợ chạy ngay trong môi trường phòng lab thử nghiệm cục bộ ("zero-config").
  - **Lưu ý quan trọng cho môi trường LAN công cộng / dùng chung:** Khóa mặc định nằm trong mã nguồn công khai, do đó trong môi trường mạng không tin cậy, người quản trị **bắt buộc** phải cấu hình một khóa bí mật riêng (`TCP_STREAM_TOKEN`) trên server và trong `src/wifi_credentials.h` trước khi triển khai thực tế.
- **Chống làm đứt luồng camera đang hoạt động:** Kết nối mới buộc phải vượt qua bước xác thực Challenge-Response và kiểm tra tính hợp lệ của Header gói tin (`magic == 0xAA55AA56`, `version == 3`, payload hợp lệ) thì máy chủ mới chuyển quyền `active_stream_conn`. Các gói tin thăm dò, quét cổng LAN sai định dạng hoàn toàn không làm ảnh hưởng hay ngắt quãng kết nối của ESP32.
- **Giới hạn số kết nối đồng thời (DoS Protection):** Cổng TCP áp dụng Semaphore giới hạn tối đa 8 handler đồng thời và timeout bắt tay rút ngắn xuống 2.5 giây, ngăn chặn cạn kiệt tài nguyên (Thread exhaustion) khi bị quét mạng trên LAN.
- **Tương thích & Cảnh báo firmware cũ:** Nếu thiết bị chạy firmware cũ (Protocol v2) kết nối vào, máy chủ nhận diện qua magic `0xAA55AA55` và ghi log từ chối rõ ràng yêu cầu cập nhật firmware.

### 4.3. Cơ chế Đồng Bộ Epoch An Toàn & Bảo Toàn Trạng Thái Đếm
- Khi người dùng nhấn nút Reset trên giao diện Web (gọi API REST `POST /reset`, hỗ trợ cả `GET /reset` cho tương thích ngược), máy chủ tăng `server_epoch`, lưu phiên đếm vừa hoàn tất vào lịch sử, và gửi gói phản hồi ACK 4 byte: `(0x55AA << 16) | epoch`.
- **Bảo toàn số đếm và chống đột biến giả khi khởi động lại Server:**
  - Máy chủ lưu `server_epoch`, `event_id_counter`, thời gian bắt đầu phiên và số đếm tích lũy hiện hành (`last_active_counts`) vào `server_state.json`.
  - Khi khởi động lại, máy chủ nạp lại trạng thái tích lũy vào `current_data` và đồng bộ theo epoch của ESP32 (`ep >= server_epoch`), **tuyệt đối không gửi lệnh reset** và **không ghi nhận đột biến giả** đối với số đếm đã tích lũy từ trước.
- Trên ESP32, bộ đệm tích lũy `reset_rx_buf[4]` tiếp nhận gói ACK qua nhiều lần `recv()` phi phong bế (non-blocking) nếu xảy ra phân mảnh TCP, đảm bảo chỉ thực thi reset khi nhận đủ trọn vẹn 4 bytes. Đồng thời xóa bộ nhớ theo dõi đối tượng tạm dừng (`dormant_tracks`) để chuẩn bị cho phiên đếm mới.

### 4.4. Tự Động Dò Tìm Máy Chủ Có Chữ Ký Xác Thực (Secure UDP Auto-Discovery)
- Khi khởi động, ESP32 phát gói UDP Broadcast trên cổng `5002` để tự động lấy địa chỉ IP của máy chủ trong mạng LAN.
- **Bắt buộc xác thực chữ ký UDP:** Gói phản hồi từ server bắt buộc phải đi kèm chữ ký xác thực 16 ký tự: `SHA-256(server_ip + ":" + TCP_STREAM_TOKEN)[:16]`. ESP32 kiểm tra nghiêm ngặt:
  1. IP gửi gói UDP phải trùng khớp với IP công bố bên trong gói tin.
  2. Chữ ký xác thực phải tồn tại và khớp chính xác với mã băm tính từ `TCP_STREAM_TOKEN`. Mọi phản hồi thiếu chữ ký hoặc sai chữ ký đều bị loại bỏ ngay lập tức.
- Nếu không có phản hồi UDP (ví dụ Router bật AP Isolation), ESP32 tự động fallback về `DEFAULT_SERVER_HOST` được cấu hình hoặc IP Gateway.

---

## 5. Khởi Chạy Máy Chủ & Cấu Hình Bảo Mật

### 5.1. Khởi động nhanh
Mặc định hệ thống khởi động an toàn trên giao diện loopback cục bộ (`127.0.0.1`).
Trên Windows, chạy tệp kịch bản:
```cmd
run_server.bat
```
Hoặc khởi chạy trực tiếp bằng Python:
```bash
python server.py
```
Giao diện quản lý hiển thị tại: [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

### 5.2. Biến Môi Trường Cấu Hình Bảo Mật
| Biến môi trường | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `SERVER_BIND_HOST` | `127.0.0.1` | Địa chỉ lắng nghe Web. Đổi thành `0.0.0.0` để cho phép các thiết bị khác trong mạng LAN truy cập. |
| `TCP_BIND_HOST` | Kế thừa `SERVER_BIND_HOST` (`127.0.0.1`) | Địa chỉ lắng nghe kênh TCP stream từ ESP32. Mặc định chỉ nhận nội bộ loopback `127.0.0.1` để ngăn chặn lộ luồng ra LAN. Đổi thành `0.0.0.0` để nhận luồng từ ESP32 trong mạng LAN. |
| `SERVER_AUTH_TOKEN`| Tự động sinh khi mở LAN | Khóa bảo mật API Web. Khi chạy nội bộ `127.0.0.1`, xác thực mở để thuận tiện phát triển. Khi mở ra mạng LAN (`0.0.0.0`), nếu không đặt biến này hoặc đặt rỗng, hệ thống sẽ tự động tạo một khóa bí mật ngẫu nhiên bảo mật cao và in ra console. |
| `TCP_STREAM_TOKEN` | Khóa PSK tích hợp sẵn (chỉ trên local) | Khóa bí mật xác thực thiết bị ESP32 (độc lập hoàn toàn với `SERVER_AUTH_TOKEN`). Khi mở cổng TCP ra mạng LAN (`0.0.0.0`), máy chủ **từ chối khóa mặc định công khai** và tự động sinh khóa ngẫu nhiên (trừ khi bật `ALLOW_INSECURE_DEFAULT_PSK=1`). Có thể cấu hình khóa riêng biệt bằng cách đặt biến môi trường và khai báo `#define TCP_STREAM_TOKEN` trong `src/wifi_credentials.h`. |
| `ALLOW_INSECURE_DEFAULT_PSK` | `0` (`server.py` trực tiếp); `1` khi chạy qua `run_server.bat` / `post_upload.py` | Cho phép sử dụng khóa mặc định công khai khi mở TCP ra mạng LAN (chỉ khuyến nghị cho phòng lab thử nghiệm kín). Khi chạy `python server.py` trực tiếp, mặc định là `0` để bảo vệ an toàn hệ thống; các script tiện ích phòng lab `run_server.bat` và `post_upload.py` tự bật `TCP_BIND_HOST=0.0.0.0` và `ALLOW_INSECURE_DEFAULT_PSK=1` để ESP32 kết nối ngay. |

> **Hướng dẫn cấu hình bảo mật hoàn chỉnh khi mở ra mạng LAN:**
> Khi mở máy chủ ra mạng LAN (`SERVER_BIND_HOST=0.0.0.0`), hãy thiết lập độc lập cả token Web lẫn token thiết bị.
> 
> - **Trên Windows Command Prompt (CMD):**
>   ```cmd
>   set SERVER_BIND_HOST=0.0.0.0
>   set SERVER_AUTH_TOKEN=MatKhauWebCuaBan_123
>   set TCP_STREAM_TOKEN=KhoaThietBiBiMat_456
>   python server.py
>   ```
> - **Trên Windows PowerShell:**
>   ```powershell
>   $env:SERVER_BIND_HOST="0.0.0.0"
>   $env:SERVER_AUTH_TOKEN="MatKhauWebCuaBan_123"
>   $env:TCP_STREAM_TOKEN="KhoaThietBiBiMat_456"
>   python server.py
>   ```
> - **Trên Linux / macOS (Bash):**
>   ```bash
>   export SERVER_BIND_HOST="0.0.0.0"
>   export SERVER_AUTH_TOKEN="MatKhauWebCuaBan_123"
>   export TCP_STREAM_TOKEN="KhoaThietBiBiMat_456"
>   python server.py
>   ```
> 
> 1. **Bảo vệ Web & API:** Truy cập Web UI và các API nhạy cảm (`/reset`, `/clear_history`, `/upload`, `/snapshot`, `/video_feed`, `/status`) bằng Header `X-Auth-Token: MatKhauWebCuaBan_123` hoặc tham số `?token=MatKhauWebCuaBan_123`.
> 2. **Bảo vệ Thiết bị ESP32:** Mở tệp `src/wifi_credentials.h` và thêm dòng cấu hình trùng khớp:
>    ```c
>    #define TCP_STREAM_TOKEN "KhoaThietBiBiMat_456"
>    ```
>    Sau đó tiến hành biên dịch và nạp firmware cho ESP32. Cơ chế này đảm bảo Web token không làm ảnh hưởng đến kết nối của ESP32, đồng thời loại bỏ rủi ro lộ khóa mặc định trên mạng LAN.
> 
> *(Lưu ý: Nếu không tự đặt `TCP_STREAM_TOKEN`, server sẽ tự sinh một khóa ngẫu nhiên và lưu bền vững vào `server_state.json`. Khóa này sẽ được bảo toàn qua các lần restart server, giúp ESP32 duy trì kết nối ổn định mà không cần nạp lại firmware).*

---

## 6. Triển Khai Giao Diện Web & Dữ Liệu Lên Cloudflare (`mo-hinh-dem-va-phan-loai`)

> **Địa chỉ Web đã triển khai trực tiếp trên Cloudflare:**
> **https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev**
> *(Lưu ý quy tắc DNS: ký tự gạch dưới `_` không hợp lệ trong tên miền Web/Cloudflare theo RFC 1123, do đó tên miền chuẩn tương ứng là `mo-hinh-dem-va-phan-loai`.)*

1. **Cập nhật dữ liệu đếm mới nhất lên Cloudflare (1 click):**
   Chạy `deploy_cloudflare.bat` (hoặc hai lệnh sau):
   ```bash
   python sync_web_data.py
   cf deploy ./web
   ```
2. **Bật tự động triển khai mỗi khi push GitHub (`Hasatee/counting_web`):**
   - Mở Cloudflare Dashboard → **Workers & Pages** → chọn **`mo-hinh-dem-va-phan-loai`** → **Settings** → **Build** → **Connect** tới repo `Hasatee/counting_web` (nhánh `main`, lệnh triển khai `npx cf deploy ./web`).
3. **Xem Camera ESP32-S3 thời gian thực từ xa qua Cloudflare Tunnel:**
   - Khởi chạy `run_server.bat` (khuyến nghị đặt thêm `SERVER_AUTH_TOKEN` để bảo vệ nút Reset), sau đó chạy `run_cloudflare_tunnel.bat`.
   - Sao chép URL `https://*.trycloudflare.com` (hoặc tên miền riêng nếu gắn domain vào Cloudflare DNS) và dán vào thanh **"Liên kết trực tiếp Camera ESP32-S3"** trên trang **https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev**.

---

## 7. Chạy Kiểm Thử Tự Động (Unit Testing)

Dự án có sẵn bộ kiểm thử tự động toàn diện trong thư mục `test/` kiểm tra các thành phần phần mềm máy chủ và giao thức:
- **Kiểm thử REST API:** Xác thực các endpoint `/health`, `/status`, `/reset` (phương thức `POST` và `GET`), `/clear_history`, `/export_csv` (dạng streaming tránh tràn RAM).
- **Kiểm thử Bảo mật:** Kiểm tra cơ chế chặn truy cập trái phép khi bật `SERVER_AUTH_TOKEN`, kiểm tra từ chối header giả mạo, token sai và thăm dò port.
- **Kiểm thử Bắt tay Thử thách - Phản hồi:** Kiểm tra luồng xác thực `CHALLENGE:<nonce>` và phản hồi băm SHA-256 bảo vệ PSK khỏi nghe lén.
- **Kiểm thử Đối chiếu Trực tiếp C++ / Python:** Trích xuất và phân tích trực tiếp cú pháp struct `StreamPacketHeader` trong tệp `src/main.cpp`, kiểm tra thuộc tính packed, kiểu dữ liệu C++, thứ tự trường và offset từng byte khớp với `HEADER_FMT` trong Python.
- **Kiểm thử Bảo toàn Trạng thái khi Restart:** Kiểm tra duy trì `server_epoch` không làm reset số đếm ESP32 và đảm bảo `event_id_counter` tăng đơn điệu không bị trùng ID cũ.
- **Kiểm thử Lưu trữ Sự kiện & Xuất Báo cáo:** Kiểm tra khả năng lưu trữ không giới hạn vào `detection_events.jsonl` (vượt ngưỡng 500 sự kiện trong RAM) và xuất đầy đủ ra CSV UTF-8.
- *Lưu ý về phạm vi kiểm thử:* Các tầng phần cứng vật lý (truyền nhận tín hiệu DVP camera OV2640, thanh ghi I2C màn hình LCD, phần mở rộng tập lệnh vector SIMD ESP-NN, phân bổ Octal PSRAM) được xác minh và kiểm thử trực tiếp trên phần cứng ESP32-S3.

Chạy bộ kiểm thử tự động:
```bash
python -m unittest test.test_server
```
Hoặc:
```bash
python -c "import sys; sys.path.insert(0, 'test'); import unittest, test_server; suite = unittest.TestLoader().loadTestsFromModule(test_server); unittest.TextTestRunner(verbosity=2).run(suite)"
```

---

## 8. Giấy Phép & Bản Quyền (License & Terms)

- **Mã nguồn lõi suy luận nhúng (Edge Impulse SDK Runtime):** Thư viện runtime trong `lib/do_an_inferencing/src/edge-impulse-sdk` sử dụng các thành phần mã nguồn mở bên thứ ba bao gồm TensorFlow Lite for Microcontrollers (Apache-2.0), CMSIS-DSP (Apache-2.0) và KissFFT (BSD-3-Clause).
- **Trọng số & Mô hình suy luận FOMO sinh tự động (`model-parameters/`, `tflite-model/`):** Được huấn luyện và trích xuất từ nền tảng **Edge Impulse Studio**. Các tệp này chịu sự chi phối bởi **Điều khoản dịch vụ Edge Impulse (Edge Impulse Terms of Service)**: [https://edgeimpulse.com/legal/terms-of-service](https://edgeimpulse.com/legal/terms-of-service). Việc sử dụng cho mục đích thương mại hoặc phân phối lại yêu cầu gói tài khoản/subscription Edge Impulse phù hợp theo chính sách của Edge Impulse Inc.
- **Mã nguồn ứng dụng dự án:** Toàn bộ firmware ESP32-S3, giao thức truyền tin TCP v3, script build và dashboard Flask thuộc bản quyền tác giả đồ án tốt nghiệp.
