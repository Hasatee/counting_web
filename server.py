# ==============================================================================
# HỆ THỐNG PHÂN LOẠI & ĐẾM ĐỐI TƯỢNG AI (ESP32-S3 + FLASK WEB DASHBOARD)
# Chức năng:
#   - Nhận luồng TCP từ ESP32-S3 (Mục tiêu 20-30 FPS)
#   - Tự động phát hiện IP Server qua UDP Broadcast (Port 5002)
#   - Ghi nhận và hiển thị lịch sử đếm ốc (Screws) & tán (Nuts) theo thời gian thực (Real-time Detection Log)
#   - Lưu trữ bền vững lịch sử các phiên đếm (Session History) vào JSON
#   - Xuất dữ liệu báo cáo Excel (CSV UTF-8 BOM chuẩn tiếng Việt)
#   - Xác thực & bảo vệ API chống can thiệp trái phép từ thiết bị lạ trong mạng
# ==============================================================================

import os
import json
from pathlib import Path
from functools import wraps
from urllib.parse import urlparse
from flask import Flask, request, jsonify, render_template_string, Response, stream_with_context
from collections import deque
import threading
import time
import datetime
import socket
import struct
import sys
import io
import csv
import itertools
import logging
import hashlib
import atexit
import signal

# Tắt log spam HTTP request của Werkzeug để tiết kiệm tài nguyên CPU
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# Cấu hình UTF-8 cho console terminal
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ----- CẤU HÌNH MÁY CHỦ & TRẠNG THÁI TOÀN CỤC -----
import secrets

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # Giới hạn 2 MB tránh tấn công tràn RAM qua /upload

# ----- ĐẶC TẢ GIAO THỨC TRUYỀN DẪN TCP STREAM V3 -----
MAGIC_V2 = 0xAA55AA55
MAGIC_V3 = 0xAA55AA56
PROTOCOL_NAME = "tcp-stream-v3"
PROTOCOL_VERSION = 3
HEADER_FMT = "<I6H3I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

# ----- CÁC TỆP DỮ LIỆU BỀN VỮNG -----
SESSION_FILE = Path(__file__).resolve().parent / "session_history.json"
EVENTS_FILE = Path(__file__).resolve().parent / "detection_events.jsonl"
STATE_FILE = Path(os.environ.get("SERVER_STATE_FILE", str(Path(__file__).resolve().parent / "server_state.json")))
SERVER_SCRIPT_MTIME = int(Path(__file__).resolve().stat().st_mtime)

# ----- TRẠNG THÁI TOÀN CỤC & ĐỒNG BỘ ĐA LUỒNG -----
latest_frame = None
latest_frame_time = 0
current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
server_epoch = 0
esp32_connected = False
esp32_client_ip = ""
frame_generation = 0
server_measured_fps = 0.0

tcp_server_ready = False
tcp_bind_error = ""

# Giới hạn kết nối TCP đồng thời (chống cạn kiệt tài nguyên / DoS thread exhaustion)
MAX_CONCURRENT_TCP_CLIENTS = 8
active_handlers_sem = threading.Semaphore(MAX_CONCURRENT_TCP_CLIENTS)

# Đồng bộ hóa đa luồng (RLock cho phép gọi lồng nhau an toàn)
data_lock = threading.RLock()
frame_cond = threading.Condition(data_lock)
file_io_lock = threading.Lock()
SAVE_STATE_ON_EXIT = True

# Quản lý kết nối TCP Socket đang hoạt động
active_stream_conn = None
active_stream_lock = threading.Lock()

# ----- BỘ NHỚ LỊCH SỬ THỜI GIAN THỰC & PHIÊN ĐẾM BỀN VỮNG -----
realtime_events = deque(maxlen=500)
session_history = deque(maxlen=500)
event_id_counter = 0
session_id_counter = 0
session_start_dt = datetime.datetime.now()

auto_generated_tcp_token = ""
auto_generated_web_token = ""


def _atomic_write_json(target_path: Path, payload, ensure_ascii: bool = True):
    """Ghi tệp JSON nguyên tử (tmp + os.replace) dưới file_io_lock để chống hỏng tệp khi crash hoặc ghi đồng thời."""
    with file_io_lock:
        tmp_path = target_path.with_name(f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=ensure_ascii, indent=2)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(4):
                try:
                    os.replace(tmp_path, target_path)
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass


def save_server_state():
    """Lưu epoch, event counter, số đếm tích lũy và token tự sinh để không bị mất khi khởi động lại máy chủ."""
    try:
        with data_lock:
            state = {
                "server_epoch": server_epoch,
                "event_id_counter": event_id_counter,
                "session_start_time": session_start_dt.isoformat(),
                "last_active_counts": {
                    "ts": current_data.get("ts", 0),
                    "tn": current_data.get("tn", 0)
                }
            }
            if auto_generated_tcp_token:
                state["auto_generated_tcp_token"] = auto_generated_tcp_token
            if auto_generated_web_token:
                state["auto_generated_web_token"] = auto_generated_web_token
        _atomic_write_json(STATE_FILE, state, ensure_ascii=True)
    except Exception as e:
        print(f"[State] Lỗi lưu {STATE_FILE.name}: {e}", flush=True)


def load_server_state():
    """Nạp trạng thái epoch, event counter và số đếm tích lũy từ tệp JSON."""
    global server_epoch, event_id_counter, session_start_dt, current_data, auto_generated_tcp_token, auto_generated_web_token
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
                server_epoch = state.get("server_epoch", 0)
                event_id_counter = state.get("event_id_counter", 0)
                if "auto_generated_tcp_token" in state:
                    auto_generated_tcp_token = state["auto_generated_tcp_token"].strip()
                if "auto_generated_web_token" in state:
                    auto_generated_web_token = state["auto_generated_web_token"].strip()
                if "session_start_time" in state:
                    try:
                        session_start_dt = datetime.datetime.fromisoformat(state["session_start_time"])
                    except Exception:
                        pass
                last_counts = state.get("last_active_counts", {})
                last_ts = int(last_counts.get("ts", 0))
                last_tn = int(last_counts.get("tn", 0))
                with data_lock:
                    current_data["ts"] = last_ts
                    current_data["tn"] = last_tn
                    current_data["epoch"] = server_epoch
                print(f"[State] Đã nạp trạng thái: epoch={server_epoch}, event_id={event_id_counter}, counts=(ts={last_ts}, tn={last_tn})", flush=True)
        except Exception as e:
            print(f"[State] Lỗi nạp {STATE_FILE.name}: {e}", flush=True)

    # Đảm bảo event_id_counter luôn lớn hơn hoặc bằng ID lớn nhất trong EVENTS_FILE
    if EVENTS_FILE.exists():
        try:
            max_id = 0
            with open(EVENTS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            ev = json.loads(line)
                            max_id = max(max_id, ev.get("id", 0))
                        except Exception:
                            pass
            if max_id > event_id_counter:
                event_id_counter = max_id
        except Exception as e:
            print(f"[State] Lỗi kiểm tra ID sự kiện từ {EVENTS_FILE.name}: {e}", flush=True)


def record_current_session_to_history():
    """Ghi nhận phiên đếm hiện tại vào session_history nếu có sản phẩm đã đếm."""
    global session_id_counter, session_start_dt
    with data_lock:
        cur_ts = current_data.get("ts", 0)
        cur_tn = current_data.get("tn", 0)
        if cur_ts > 0 or cur_tn > 0:
            session_id_counter += 1
            now_dt = datetime.datetime.now()
            session_record = {
                "session_id": session_id_counter,
                "start_time": session_start_dt.strftime("%H:%M:%S"),
                "end_time": now_dt.strftime("%H:%M:%S"),
                "total_screws": cur_ts,
                "total_nuts": cur_tn,
                "total_items": cur_ts + cur_tn
            }
            session_history.appendleft(session_record)
            save_session_history()
            session_start_dt = now_dt
            return True
        return False


def append_event_log(ev):
    """Ghi sự kiện đếm nối tiếp vào tệp jsonl bền vững (không bị giới hạn 500 mục khi xuất CSV)."""
    try:
        with file_io_lock:
            with open(EVENTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[Sự kiện] Lỗi ghi {EVENTS_FILE.name}: {e}", flush=True)


def load_session_history():
    """Nạp lịch sử các phiên đếm từ tệp JSON khi máy chủ khởi động."""
    global session_id_counter, session_history
    if SESSION_FILE.exists():
        try:
            with open(SESSION_FILE, "r", encoding="utf-8") as f:
                records = json.load(f)
                if isinstance(records, list):
                    with data_lock:
                        for r in reversed(records[:500]):
                            session_history.appendleft(r)
                            sid = r.get("session_id", 0)
                            if sid > session_id_counter:
                                session_id_counter = sid
            print(f"[Lịch sử] Đã nạp {len(session_history)} phiên từ {SESSION_FILE.name}", flush=True)
        except Exception as e:
            print(f"[Lịch sử] Lỗi nạp lịch sử từ {SESSION_FILE.name}: {e}", flush=True)


def save_session_history():
    """Lưu lịch sử các phiên đếm ra tệp JSON nguyên tử để không bị mất khi khởi động lại máy chủ."""
    try:
        with data_lock:
            records = list(session_history)
        _atomic_write_json(SESSION_FILE, records, ensure_ascii=False)
    except Exception as e:
        print(f"[Lịch sử] Lỗi lưu {SESSION_FILE.name}: {e}", flush=True)


# Nạp lịch sử phiên và toàn bộ trạng thái bền vững trước tiên khi tải module
load_session_history()
load_server_state()

# ----- CẤU HÌNH MÁY CHỦ & BẢO MẬT TRUY CẬP (SAU KHI ĐÃ NẠP TRẠNG THÁI BỀN VỮNG) -----
# Mặc định lắng nghe trên 127.0.0.1 để ngăn chặn thiết bị ngoài truy cập trái phép.
# Có thể đổi thành 0.0.0.0 bằng biến môi trường SERVER_BIND_HOST khi cần chia sẻ trong LAN.
SERVER_BIND_HOST = os.environ.get("SERVER_BIND_HOST", "127.0.0.1")
TCP_BIND_HOST = os.environ.get("TCP_BIND_HOST", SERVER_BIND_HOST)

new_token_generated = False

# Quản lý Token xác thực Web API:
# - Nếu SERVER_AUTH_TOKEN được thiết lập trong biến môi trường: sử dụng giá trị đó.
# - Nếu chạy trên 127.0.0.1 (local) và không đặt token: mở chế độ dev nội bộ (không bắt buộc token).
# - Nếu mở ra mạng ngoài (SERVER_BIND_HOST != "127.0.0.1"): Tuyệt đối không cho phép token rỗng
#   vô hiệu hóa xác thực (trừ khi bật tường minh ALLOW_INSECURE_NO_AUTH=1). Tự động tạo hoặc nạp lại token ngẫu nhiên.
_raw_token = os.environ.get("SERVER_AUTH_TOKEN")
parsed_token = _raw_token.strip() if _raw_token is not None else ""

if SERVER_BIND_HOST != "127.0.0.1":
    allow_insecure = os.environ.get("ALLOW_INSECURE_NO_AUTH", "0").strip().lower() in ("1", "true", "yes")
    if not parsed_token and not allow_insecure:
        if auto_generated_web_token:
            SERVER_AUTH_TOKEN = auto_generated_web_token
            print("\n" + "=" * 72)
            print(f"[BẢO MẬT LAN] Máy chủ đang lắng nghe trên mạng LAN ({SERVER_BIND_HOST}).")
            print("Tái sử dụng khóa bảo mật Web API đã lưu từ phiên trước:")
            print(f"  >>> SERVER_AUTH_TOKEN = {SERVER_AUTH_TOKEN}")
            print("Vui lòng truyền token này qua header 'X-Auth-Token' hoặc tham số '?token=' khi gọi API.")
            print("=" * 72 + "\n", flush=True)
        else:
            SERVER_AUTH_TOKEN = secrets.token_hex(16)
            auto_generated_web_token = SERVER_AUTH_TOKEN
            new_token_generated = True
            print("\n" + "=" * 72)
            print(f"[BẢO MẬT LAN] Máy chủ đang lắng nghe trên mạng LAN ({SERVER_BIND_HOST}).")
            print("Biến môi trường SERVER_AUTH_TOKEN chưa được đặt hoặc bị rỗng!")
            print(f"Hệ thống đã tự động tạo khóa bảo mật ngẫu nhiên để bảo vệ API:")
            print(f"  >>> SERVER_AUTH_TOKEN = {SERVER_AUTH_TOKEN}")
            print("Vui lòng truyền token này qua header 'X-Auth-Token' hoặc tham số '?token=' khi gọi API.")
            print("=" * 72 + "\n", flush=True)
    elif allow_insecure and not parsed_token:
        SERVER_AUTH_TOKEN = ""
        print("\n" + "!" * 72)
        print(f"[CẢNH BÁO NGUY HIỂM] Bạn đã bật ALLOW_INSECURE_NO_AUTH=1 trên mạng LAN ({SERVER_BIND_HOST})!")
        print("Tất cả các API reset, snapshot và điều khiển đều đang mở mà không có xác thực.")
        print("!" * 72 + "\n", flush=True)
    else:
        SERVER_AUTH_TOKEN = parsed_token
        if SERVER_AUTH_TOKEN.lower() in ("admin", "admin123", "123456", "password", "root"):
            print("\n" + "!" * 72)
            print(f"[CẢNH BÁO BẢO MẬT] Máy chủ đang mở trên LAN ({SERVER_BIND_HOST}) với token mặc định yếu ('{SERVER_AUTH_TOKEN}')!")
            print("Khuyến nghị thiết lập SERVER_AUTH_TOKEN phức tạp hơn để bảo vệ hệ thống.")
            print("!" * 72 + "\n", flush=True)
else:
    SERVER_AUTH_TOKEN = parsed_token

# Token xác thực thiết bị cho luồng TCP Stream:
# Khóa Pre-Shared Key (PSK) mặc định đảm bảo TCP Stream luôn luôn được bảo vệ ngay cả khi chạy mặc định (zero-config)
DEFAULT_TCP_STREAM_TOKEN = "ESP32_AI_STREAM_PSK_DEFAULT_2026"
_raw_tcp_token = os.environ.get("TCP_STREAM_TOKEN")
if _raw_tcp_token is not None and _raw_tcp_token.strip():
    TCP_STREAM_TOKEN = _raw_tcp_token.strip()
else:
    TCP_STREAM_TOKEN = DEFAULT_TCP_STREAM_TOKEN

is_tcp_on_lan = TCP_BIND_HOST not in ("127.0.0.1", "localhost")
if is_tcp_on_lan:
    allow_insecure_psk = os.environ.get("ALLOW_INSECURE_DEFAULT_PSK", "0").strip().lower() in ("1", "true", "yes")
    if TCP_STREAM_TOKEN == DEFAULT_TCP_STREAM_TOKEN:
        if not allow_insecure_psk:
            # Ngăn chặn tuyệt đối việc chấp nhận khóa công khai mặc định khi mở cổng TCP ra mạng LAN
            if auto_generated_tcp_token:
                TCP_STREAM_TOKEN = auto_generated_tcp_token
                print("\n" + "=" * 72)
                print(f"[BẢO MẬT TCP STREAM] Kênh TCP đang mở trên mạng LAN ({TCP_BIND_HOST}:5001).")
                print("Tái sử dụng khóa bảo mật TCP đã lưu từ phiên trước:")
                print(f"  >>> TCP_STREAM_TOKEN = {TCP_STREAM_TOKEN}")
                print("Đảm bảo giá trị này khớp với TCP_STREAM_TOKEN trong src/wifi_credentials.h trên ESP32.")
                print("=" * 72 + "\n", flush=True)
            else:
                TCP_STREAM_TOKEN = secrets.token_hex(16)
                auto_generated_tcp_token = TCP_STREAM_TOKEN
                new_token_generated = True
                print("\n" + "=" * 72)
                print(f"[BẢO MẬT TCP STREAM] Kênh TCP đang mở trên mạng LAN ({TCP_BIND_HOST}:5001).")
                print("Khóa TCP_STREAM_TOKEN chưa được đặt (hệ thống từ chối dùng khóa mặc định công khai).")
                print("Hệ thống đã tự động tạo khóa bí mật ngẫu nhiên bảo mật cao để bảo vệ luồng:")
                print(f"  >>> TCP_STREAM_TOKEN = {TCP_STREAM_TOKEN}")
                print("Vui lòng cấu hình cùng khóa này trong src/wifi_credentials.h trước khi nạp:")
                print(f'  #define TCP_STREAM_TOKEN "{TCP_STREAM_TOKEN}"')
                print("(Hoặc đặt biến môi trường TCP_STREAM_TOKEN=\"<khoa_cua_ban>\",")
                print(" hoặc bật ALLOW_INSECURE_DEFAULT_PSK=1 nếu chỉ thử nghiệm trong phòng lab nội bộ).")
                print("=" * 72 + "\n", flush=True)
        else:
            print("\n" + "!" * 72)
            print(f"[CẢNH BÁO NGUY HIỂM] Bạn đã bật ALLOW_INSECURE_DEFAULT_PSK=1 trên LAN ({TCP_BIND_HOST}:5001)!")
            print(f"Hệ thống đang chấp nhận khóa mặc định công khai ('{DEFAULT_TCP_STREAM_TOKEN}').")
            print("Bất kỳ ai trên cùng mạng LAN có mã nguồn đều có thể xác thực và giả mạo luồng ESP32.")
            print("!" * 72 + "\n", flush=True)

# Chỉ lưu lại server_state.json nếu CÓ TOKEN MỚI được tự sinh trong lần khởi động này.
# Vì load_server_state() đã nạp đầy đủ server_epoch, event_id_counter và last_active_counts trước đó,
# việc lưu token mới đảm bảo không bao giờ làm mất hay ghi đè các trạng thái đếm và lệnh reset đã lưu.
if new_token_generated:
    save_server_state()


def _graceful_exit():
    """Tự động lưu lại trạng thái server khi tắt tiến trình (phiên đếm tiếp tục được bảo toàn qua server_state.json)."""
    if not SAVE_STATE_ON_EXIT:
        return
    try:
        save_server_state()
    except Exception:
        pass


atexit.register(_graceful_exit)

def is_request_authenticated():
    """Kiểm tra quyền truy cập của request dựa trên SERVER_AUTH_TOKEN (chống timing attack)."""
    if not SERVER_AUTH_TOKEN:
        return True

    # 1. Header X-Auth-Token hoặc X-API-Key
    req_token = request.headers.get("X-Auth-Token") or request.headers.get("X-API-Key")
    if req_token and secrets.compare_digest(req_token.strip(), SERVER_AUTH_TOKEN):
        return True

    # 2. Tham số query string ?token=...
    query_token = request.args.get("token")
    if query_token and secrets.compare_digest(query_token.strip(), SERVER_AUTH_TOKEN):
        return True

    # 3. Header Authorization: Bearer <token>
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        if secrets.compare_digest(auth_header[7:].strip(), SERVER_AUTH_TOKEN):
            return True

    return False

def require_auth(func):
    """Decorator bảo vệ endpoint API yêu cầu xác thực."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not is_request_authenticated():
            return jsonify({
                "error": "Unauthorized",
                "message": "Yêu cầu mã xác thực hợp lệ (SERVER_AUTH_TOKEN) qua header 'X-Auth-Token' hoặc tham số '?token='"
            }), 401
        return func(*args, **kwargs)
    return wrapper

# Tạo ảnh placeholder mặc định (320x320) khi camera chưa kết nối
def _load_placeholder_font(size=13):
    from PIL import ImageFont
    for candidate in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            if os.path.exists(candidate):
                return ImageFont.truetype(candidate, size=size)
        except Exception:
            pass
    return None

def create_placeholder_jpeg(message=None):
    if message is None:
        message = (
            "Đang chờ kết nối từ ESP32-S3..."
            if is_tcp_on_lan
            else "TCP 5001 chỉ mở 127.0.0.1! Chạy run_server.bat"
        )
    try:
        from PIL import Image, ImageDraw
        img = Image.new('RGB', (320, 320), color=(15, 23, 42))
        d = ImageDraw.Draw(img)
        border_col = (245, 158, 11) if is_tcp_on_lan else (239, 68, 68)
        d.rounded_rectangle([(10, 10), (310, 310)], radius=14, outline=border_col, width=3)
        font_title = _load_placeholder_font(14)
        font_body = _load_placeholder_font(12)
        if font_title and font_body:
            d.text((160, 118), "AI CAMERA STREAM (320x320)", fill=border_col, font=font_title, anchor="mm")
            d.text((160, 156), message, fill=(226, 232, 240) if is_tcp_on_lan else (252, 165, 165), font=font_body, anchor="mm")
            sub = f"TCP: {TCP_BIND_HOST}:5001 | UDP Auto: 5002"
            d.text((160, 192), sub, fill=(148, 163, 184), font=font_body, anchor="mm")
        else:
            ascii_msg = "Waiting for ESP32-S3..." if is_tcp_on_lan else "TCP 127.0.0.1 ONLY - Run run_server.bat"
            d.text((68, 115), "AI CAMERA STREAM (320x320)", fill=border_col)
            d.text((40, 152), ascii_msg, fill=(148, 163, 184))
            d.text((55, 188), f"TCP: {TCP_BIND_HOST}:5001 | UDP: 5002", fill=(100, 116, 139))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=85)
        return buf.getvalue()
    except Exception:
        # Fallback 1x1 JPEG nếu không có thư viện PIL
        return b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' ",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9'

PLACEHOLDER_FRAME = create_placeholder_jpeg()

# Lấy danh sách IP nội bộ của máy chủ
def get_local_ips():
    ips = []
    try:
        import psutil
        for iface, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family == socket.AF_INET and not addr.address.startswith("127."):
                    ips.append(addr.address)
    except Exception:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ips.append(s.getsockname()[0])
            s.close()
        except Exception:
            ips.append("127.0.0.1")
    return ips if ips else ["127.0.0.1"]

# Lấy địa chỉ IP chính xác nhất của máy chủ để phản hồi UDP
def get_best_server_ip(client_ip=None):
    ips = get_local_ips()
    if client_ip and "." in client_ip:
        client_subnet = ".".join(client_ip.split(".")[:3])
        for ip in ips:
            if ".".join(ip.split(".")[:3]) == client_subnet:
                return ip

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if not ip.startswith("127."):
            return ip
    except Exception:
        pass

    for ip in ips:
        if not ip.startswith("192.168.161.") and not ip.startswith("192.168.174.") and not ip.startswith("127."):
            return ip

    return ips[0]

# ----- HÀM GHI NHẬN SỰ KIỆN ĐẾM THỜI GIAN THỰC (THREAD-SAFE) -----
def check_and_record_event(ts, tn):
    """
    Bắt sự kiện tăng số lượng đếm và ghi vào realtime_events.
    LƯU Ý: Hàm này PHẢI được gọi khi đang giữ data_lock hoặc frame_cond.
    """
    global event_id_counter
    prev_ts = current_data.get("ts", 0)
    prev_tn = current_data.get("tn", 0)

    delta_s = ts - prev_ts
    delta_n = tn - prev_tn

    # Chỉ ghi nhận khi có sự tăng thực sự (delta > 0).
    # Tuyệt đối bỏ qua trường hợp reset hoặc reconnect (delta <= 0) để không ghi nhầm số âm.
    if delta_s > 0 or delta_n > 0:
        event_id_counter += 1
        now_dt = datetime.datetime.now()
        time_str = now_dt.strftime("%H:%M:%S") + f".{int(now_dt.microsecond / 1000):03d}"

        event_record = {
            "id": event_id_counter,
            "time": time_str,
            "delta_s": delta_s if delta_s > 0 else 0,
            "delta_n": delta_n if delta_n > 0 else 0,
            "total_s": ts,
            "total_n": tn,
            "total_all": ts + tn
        }
        realtime_events.appendleft(event_record)
        append_event_log(event_record)
        return True
    return False

# ------ GIAO DIỆN WEB DASHBOARD HIỆN ĐẠI & LỊCH SỬ THỜI GIAN THỰC -------
INDEX_HTML = """
<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Hệ Thống Phân Loại & Đếm Đối Tượng AI (Real-time History)</title>
    <style>
        * {
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: #0f172a;
            color: #f1f5f9;
            text-align: center;
            margin: 0;
            padding: 16px;
        }
        .header {
            margin-bottom: 14px;
        }
        h2 {
            margin: 0 0 6px 0;
            color: #f59e0b;
            font-size: 24px;
            font-weight: 700;
            letter-spacing: -0.5px;
        }
        .conn-bar {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 12px;
            font-size: 13px;
            font-weight: 600;
            padding: 6px 16px;
            border-radius: 9999px;
            transition: all 0.3s ease;
        }
        .conn-online {
            background: rgba(34, 197, 94, 0.15);
            color: #4ade80;
            border: 1px solid rgba(74, 222, 128, 0.4);
            box-shadow: 0 0 12px rgba(34, 197, 94, 0.2);
        }
        .conn-offline {
            background: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border: 1px solid rgba(251, 191, 36, 0.4);
        }
        .badge-bar {
            display: flex;
            justify-content: center;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 14px;
        }
        .fps-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
            background: #1e293b;
            border: 1px solid #334155;
        }
        .fps-camera {
            color: #38bdf8;
            border-color: rgba(56, 189, 248, 0.3);
        }
        .fps-stream {
            color: #a78bfa;
            border-color: rgba(167, 139, 250, 0.3);
        }
        .latency-badge {
            color: #34d399;
            border-color: rgba(52, 211, 153, 0.3);
        }
        .img-container {
            position: relative;
            width: 100%;
            max-width: 324px;
            margin: 0 auto 14px auto;
            transition: max-width 0.2s ease;
        }
        .img-container.zoom-hd {
            max-width: 444px;
        }
        .img-box {
            width: 100%;
            aspect-ratio: 1 / 1;
            border: 2px solid #334155;
            border-radius: 14px;
            overflow: hidden;
            background: #090d16;
            box-shadow: 0 12px 32px -4px rgba(0, 0, 0, 0.6);
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s ease;
        }
        .img-box.online {
            border-color: #f59e0b;
            box-shadow: 0 12px 32px -4px rgba(245, 158, 11, 0.25);
        }
        .img-box img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
            border-radius: 12px;
            transition: filter 0.2s;
        }
        .render-native {
            image-rendering: auto;
            filter: none;
        }
        .render-hd {
            image-rendering: auto;
            image-rendering: -webkit-optimize-contrast;
            filter: contrast(1.08) brightness(1.02) saturate(1.20);
        }
        .quality-toggle {
            display: flex;
            justify-content: center;
            gap: 8px;
            margin-top: 8px;
            margin-bottom: 14px;
        }
        .q-btn {
            background: #1e293b;
            color: #94a3b8;
            border: 1px solid #334155;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.15s;
        }
        .q-btn.active {
            background: #3b82f6;
            color: #ffffff;
            border-color: #60a5fa;
            box-shadow: 0 0 10px rgba(59, 130, 246, 0.4);
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
            max-width: 440px;
            margin: 0 auto 14px auto;
        }
        .card {
            background: #1e293b;
            padding: 14px 10px;
            border-radius: 12px;
            border: 1px solid #334155;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
            transition: transform 0.1s;
        }
        .card:hover {
            transform: translateY(-2px);
        }
        .card .val {
            font-size: 30px;
            font-weight: 800;
            line-height: 1.1;
        }
        .card.screw .val {
            color: #f87171;
        }
        .card.nut .val {
            color: #4ade80;
        }
        .card .lbl {
            font-size: 13px;
            color: #94a3b8;
            margin-top: 6px;
            font-weight: 500;
        }
        .card.highlight {
            background: #1e2238;
            border-color: #3b82f6;
        }
        .card.highlight .val {
            color: #60a5fa;
        }
        .btn-reset {
            background: linear-gradient(135deg, #f59e0b, #d97706);
            color: #ffffff;
            border: none;
            padding: 12px 30px;
            font-size: 15px;
            font-weight: 700;
            border-radius: 10px;
            cursor: pointer;
            box-shadow: 0 6px 16px rgba(245, 158, 11, 0.35);
            transition: all 0.15s ease-in-out;
            margin-bottom: 16px;
        }
        .btn-reset:hover {
            background: linear-gradient(135deg, #fbbf24, #f59e0b);
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(245, 158, 11, 0.45);
        }
        .btn-reset:active {
            transform: scale(0.97);
        }

        /* ----- KHU VỰC BẢNG LỊCH SỬ THỜI GIAN THỰC & PHIÊN ĐẾM ----- */
        .history-wrapper {
            max-width: 680px;
            margin: 0 auto 20px auto;
            text-align: left;
        }
        .history-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 16px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        }
        .history-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid #334155;
        }
        .history-title {
            font-size: 15px;
            font-weight: 700;
            color: #f59e0b;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .history-actions {
            display: flex;
            gap: 8px;
        }
        .btn-action {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            border: 1px solid transparent;
            transition: all 0.15s ease-in-out;
            text-decoration: none;
        }
        .btn-export {
            background: linear-gradient(135deg, #059669, #047857);
            color: #ffffff;
            box-shadow: 0 4px 10px rgba(5, 150, 105, 0.3);
        }
        .btn-export:hover {
            background: linear-gradient(135deg, #10b981, #059669);
            transform: translateY(-1px);
        }
        .btn-clear {
            background: #334155;
            color: #f87171;
            border-color: rgba(248, 113, 113, 0.3);
        }
        .btn-clear:hover {
            background: #475569;
            border-color: #f87171;
            transform: translateY(-1px);
        }

        /* Bảng cuộn cố định chiều cao */
        .table-scroll-container {
            max-height: 240px;
            overflow-y: auto;
            border-radius: 8px;
            border: 1px solid #334155;
            background: #0f172a;
        }
        .table-scroll-container::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        .table-scroll-container::-webkit-scrollbar-track {
            background: #0f172a;
        }
        .table-scroll-container::-webkit-scrollbar-thumb {
            background: #334155;
            border-radius: 4px;
        }
        .table-scroll-container::-webkit-scrollbar-thumb:hover {
            background: #475569;
        }

        .data-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            text-align: center;
        }
        .data-table th {
            background: #1e293b;
            color: #94a3b8;
            padding: 9px 8px;
            font-weight: 600;
            position: sticky;
            top: 0;
            z-index: 2;
            border-bottom: 1px solid #334155;
            font-size: 12px;
        }
        .data-table td {
            padding: 8px 6px;
            border-bottom: 1px solid #1e293b;
            color: #e2e8f0;
        }
        .data-table tr:hover td {
            background: rgba(51, 65, 85, 0.4);
        }
        .empty-row td {
            color: #64748b;
            font-style: italic;
            padding: 24px 8px;
        }

        /* Badge phân biệt Screw & Nut */
        .badge-item {
            display: inline-block;
            padding: 2px 7px;
            border-radius: 5px;
            font-size: 11px;
            font-weight: 700;
            margin: 1px 2px;
            white-space: nowrap;
        }
        .badge-s {
            background: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .badge-n {
            background: rgba(34, 197, 94, 0.2);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.4);
        }

        /* Hiệu ứng chớp sáng khi có hàng mới */
        @keyframes row-glow {
            0% { background: rgba(245, 158, 11, 0.35); }
            100% { background: transparent; }
        }
        .row-new td {
            animation: row-glow 1.2s ease-out;
        }

        .ip-info {
            font-size: 12px;
            color: #64748b;
            margin-top: 10px;
            line-height: 1.6;
        }
    </style>
</head>
<body>
    <div class="header">
        <h2>Hệ Thống Phân Loại & Đếm Đối Tượng AI</h2>
        <div>
            <span id="conn_status" class="conn-bar conn-offline">
                🟡 Đang dò tìm & kết nối camera ESP32-S3...
            </span>
        </div>
        <div class="badge-bar">
            <span class="fps-badge" style="color: #fbbf24; border-color: rgba(251, 191, 36, 0.35);">
                <span>📷 Ảnh:</span>
                <span id="cam_res">320×320</span>
            </span>
            <span class="fps-badge fps-camera">
                <span>⚡ Cam:</span>
                <span id="cam_fps">--</span> FPS
            </span>
            <span class="fps-badge fps-stream">
                <span>📡 Web:</span>
                <span id="web_fps">--</span> FPS
            </span>
            <span class="fps-badge" id="ai_badge" style="color: #38bdf8; border-color: rgba(56, 189, 248, 0.4);">
                <span>🧠 Xử lý AI:</span>
                <span id="ai_time">--</span> ms
            </span>
            <span class="fps-badge latency-badge">
                <span>⏱ Trễ luồng:</span>
                <span id="stream_lat">--</span> ms
            </span>
        </div>
    </div>

    <div class="img-container" id="img_container">
        <div class="img-box" id="img_box">
            <img id="cam" class="render-native" width="320" height="320" alt="Đang kết nối camera...">
        </div>
        <div class="quality-toggle">
            <button id="btn_native" class="q-btn active" onclick="setRenderMode('native')">🎯 Chuẩn gốc 320×320 (1:1)</button>
            <button id="btn_hd" class="q-btn" onclick="setRenderMode('hd')">🔍 Phóng to HD (440×440)</button>
        </div>
    </div>

    <div class="stats-grid">
        <div class="card screw">
            <div class="val" id="cs">0</div>
            <div class="lbl">Screws hiện tại</div>
        </div>
        <div class="card nut">
            <div class="val" id="cn">0</div>
            <div class="lbl">Nuts hiện tại</div>
        </div>
        <div class="card highlight">
            <div class="val" id="ts">0</div>
            <div class="lbl">Tổng Screws đã đếm</div>
        </div>
        <div class="card highlight">
            <div class="val" id="tn">0</div>
            <div class="lbl">Tổng Nuts đã đếm</div>
        </div>
    </div>

    <button class="btn-reset" onclick="handleReset()">🔄 Reset Bộ Đếm</button>

    <!-- KHU VỰC BẢNG LỊCH SỬ THỜI GIAN THỰC & PHIÊN ĐẾM -->
    <div class="history-wrapper">
        <!-- 1. BẢNG NHẬT KÝ THỜI GIAN THỰC -->
        <div class="history-card">
            <div class="history-header">
                <div class="history-title">
                    <span>📋</span> Nhật Ký Phát Hiện Thời Gian Thực (Live Detection Log)
                </div>
                <div class="history-actions">
                    <button class="btn-action btn-export" onclick="handleExportCSV()">📥 Xuất Excel (CSV)</button>
                    <button class="btn-action btn-clear" onclick="handleClearHistory()">🗑️ Xóa Lịch Sử</button>
                </div>
            </div>
            <div class="table-scroll-container">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th style="width: 25%;">Thời gian (HH:MM:SS.mmm)</th>
                            <th style="width: 30%;">Đối tượng vừa đếm</th>
                            <th style="width: 15%;">Tổng Screws</th>
                            <th style="width: 15%;">Tổng Nuts</th>
                            <th style="width: 15%;">Tổng cộng</th>
                        </tr>
                    </thead>
                    <tbody id="events_tbody">
                        <tr class="empty-row">
                            <td colspan="5">Chưa có sự kiện đếm nào trong phiên hiện tại...</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- 2. BẢNG LỊCH SỬ CÁC PHIÊN ĐẾM -->
        <div class="history-card">
            <div class="history-header">
                <div class="history-title">
                    <span>📜</span> Lịch Sử Các Phiên Đếm (Đã Reset - Session History)
                </div>
            </div>
            <div class="table-scroll-container">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th style="width: 12%;">Phiên #</th>
                            <th style="width: 22%;">Bắt đầu</th>
                            <th style="width: 22%;">Kết thúc</th>
                            <th style="width: 14%;">Tổng Screws</th>
                            <th style="width: 14%;">Tổng Nuts</th>
                            <th style="width: 16%;">Tổng cộng</th>
                        </tr>
                    </thead>
                    <tbody id="sessions_tbody">
                        <tr class="empty-row">
                            <td colspan="6">Chưa có phiên đếm nào được lưu trước đó...</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <div class="ip-info">
        Địa chỉ Máy chủ: {{ server_ips }} | Cổng TCP Stream: 5001 | Cổng Dò tìm UDP: 5002<br>
        <span id="client_info">Camera IP: Đang kết nối...</span>
    </div>

    <script>
        let activeEpoch = 0;
        let isResetting = false;
        let isConnected = false;
        let isPollingStatus = false;
        let authPromptActive = false;
        let authRejected = false;
        const camImg = document.getElementById('cam');
        const imgBox = document.getElementById('img_box');

        // Bộ nhớ đệm ID để bảo vệ hiệu năng DOM: Chỉ cập nhật bảng khi có dữ liệu mới thực sự!
        let lastRenderedEventId = -1;
        let lastRenderedSessionId = -1;

        // Quản lý token xác thực máy chủ
        const urlParams = new URLSearchParams(window.location.search);
        let authToken = urlParams.get('token') || localStorage.getItem('server_auth_token') || '';
        if (urlParams.get('token')) {
            localStorage.setItem('server_auth_token', urlParams.get('token'));
        }

        function authFetch(url, options = {}) {
            options.headers = Object.assign({}, options.headers || {});
            if (authToken) {
                options.headers['X-Auth-Token'] = authToken;
            }
            return fetch(url, options).then(res => {
                if (res.status === 401 && !authPromptActive) {
                    authPromptActive = true;
                    const entered = prompt("Máy chủ yêu cầu mã xác thực (SERVER_AUTH_TOKEN). Vui lòng nhập token:");
                    authPromptActive = false;
                    if (entered && entered.trim()) {
                        authToken = entered.trim();
                        authRejected = false;
                        localStorage.setItem('server_auth_token', authToken);
                        options.headers['X-Auth-Token'] = authToken;
                        camImg.src = getFeedUrl();
                        return fetch(url, options);
                    } else {
                        authRejected = true;
                    }
                }
                return res;
            });
        }

        function getFeedUrl() {
            return '/video_feed' + (authToken ? '?token=' + encodeURIComponent(authToken) + '&' : '?') + 't=' + Date.now();
        }

        // Khởi tạo nguồn luồng camera kèm token ngay từ lần tải đầu tiên
        camImg.src = getFeedUrl();

        // Giải phóng kết nối MJPEG ngay khi reload/đóng tab để trình duyệt không bị nghẽn socket
        window.addEventListener('beforeunload', () => {
            camImg.onload = null;
            camImg.onerror = null;
            camImg.removeAttribute('src');
        });

        // Chuyển đổi chế độ hiển thị Chuẩn gốc 320x320 (1:1) / Phóng to HD (440x440)
        function setRenderMode(mode) {
            const imgContainer = document.getElementById('img_container');
            if (mode === 'hd') {
                camImg.className = 'render-hd';
                imgContainer.className = 'img-container zoom-hd';
                document.getElementById('btn_native').className = 'q-btn';
                document.getElementById('btn_hd').className = 'q-btn active';
            } else {
                camImg.className = 'render-native';
                imgContainer.className = 'img-container';
                document.getElementById('btn_native').className = 'q-btn active';
                document.getElementById('btn_hd').className = 'q-btn';
            }
        }

        // Cập nhật độ phân giải thực tế trên Web trực tiếp từ sự kiện load frame
        camImg.onload = () => {
            if (camImg.naturalWidth > 0 && camImg.naturalHeight > 0) {
                document.getElementById('cam_res').innerText = camImg.naturalWidth + '×' + camImg.naturalHeight;
            }
        };

        // Tự phục hồi luồng hình ảnh nếu bị treo hoặc mất kết nối
        camImg.onerror = () => {
            document.getElementById('web_fps').innerText = "--";
            if (authRejected) return;
            setTimeout(() => {
                if (!authRejected) {
                    camImg.src = getFeedUrl();
                }
            }, 1200);
        };

        let stallCount = 0;

        // Render bảng sự kiện thời gian thực an toàn XSS bằng DOM API (Chỉ gọi khi có event_id mới)
        function renderRealtimeTable(events) {
            const tbody = document.getElementById('events_tbody');
            if (!events || events.length === 0) {
                const tr = document.createElement('tr');
                tr.className = 'empty-row';
                const td = document.createElement('td');
                td.colSpan = 5;
                td.textContent = 'Chưa có sự kiện đếm nào trong phiên hiện tại...';
                tr.appendChild(td);
                tbody.replaceChildren(tr);
                return;
            }

            const rows = [];
            events.forEach((ev, idx) => {
                const tr = document.createElement('tr');
                if (idx === 0) tr.className = 'row-new';

                const tdTime = document.createElement('td');
                tdTime.style.fontFamily = 'monospace';
                tdTime.style.fontSize = '11px';
                tdTime.textContent = String(ev.time ?? '--');
                tr.appendChild(tdTime);

                const tdBadge = document.createElement('td');
                if (ev.delta_s > 0) {
                    const span = document.createElement('span');
                    span.className = 'badge-item badge-s';
                    span.textContent = '+' + ev.delta_s + ' Screw';
                    tdBadge.appendChild(span);
                }
                if (ev.delta_n > 0) {
                    const span = document.createElement('span');
                    span.className = 'badge-item badge-n';
                    span.textContent = '+' + ev.delta_n + ' Nut';
                    tdBadge.appendChild(span);
                }
                tr.appendChild(tdBadge);

                const tdTs = document.createElement('td');
                tdTs.style.fontWeight = '700';
                tdTs.style.color = '#f87171';
                tdTs.textContent = String(ev.total_s ?? 0);
                tr.appendChild(tdTs);

                const tdTn = document.createElement('td');
                tdTn.style.fontWeight = '700';
                tdTn.style.color = '#4ade80';
                tdTn.textContent = String(ev.total_n ?? 0);
                tr.appendChild(tdTn);

                const tdAll = document.createElement('td');
                tdAll.style.fontWeight = '800';
                tdAll.style.color = '#38bdf8';
                tdAll.textContent = String(ev.total_all ?? 0);
                tr.appendChild(tdAll);

                rows.push(tr);
            });
            tbody.replaceChildren(...rows);
        }

        // Render bảng lịch sử các phiên đếm an toàn XSS bằng DOM API
        function renderSessionTable(sessions) {
            const tbody = document.getElementById('sessions_tbody');
            if (!sessions || sessions.length === 0) {
                const tr = document.createElement('tr');
                tr.className = 'empty-row';
                const td = document.createElement('td');
                td.colSpan = 6;
                td.textContent = 'Chưa có phiên đếm nào được lưu trước đó...';
                tr.appendChild(td);
                tbody.replaceChildren(tr);
                return;
            }

            const rows = [];
            sessions.forEach(ss => {
                const tr = document.createElement('tr');
                const cols = [
                    { text: '#' + String(ss.session_id ?? ''), weight: '700', color: '#f59e0b' },
                    { text: String(ss.start_time ?? '--'), weight: '', color: '' },
                    { text: String(ss.end_time ?? '--'), weight: '', color: '' },
                    { text: String(ss.total_screws ?? 0), weight: '700', color: '#f87171' },
                    { text: String(ss.total_nuts ?? 0), weight: '700', color: '#4ade80' },
                    { text: String(ss.total_items ?? 0), weight: '800', color: '#38bdf8' }
                ];
                cols.forEach(c => {
                    const td = document.createElement('td');
                    if (c.weight) td.style.fontWeight = c.weight;
                    if (c.color) td.style.color = c.color;
                    td.textContent = c.text;
                    tr.appendChild(td);
                });
                rows.push(tr);
            });
            tbody.replaceChildren(...rows);
        }

        // Polling trạng thái tuần tự (tránh chồng chéo request & bão prompt khi gặp 401)
        function pollStatusLoop() {
            if (isResetting || isPollingStatus || authRejected) {
                setTimeout(pollStatusLoop, authRejected ? 2000 : 120);
                return;
            }
            isPollingStatus = true;

            authFetch('/status')
                .then(r => {
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.json();
                })
                .then(d => {
                    const connBadge = document.getElementById('conn_status');
                    const clientInfo = document.getElementById('client_info');

                    if (d.connected) {
                        connBadge.className = 'conn-bar conn-online';
                        connBadge.innerText = '🟢 ESP32-S3 Đã kết nối (Thời gian thực)';
                        imgBox.className = 'img-box online';
                        if (d.client_ip) {
                            clientInfo.innerText = 'Camera IP: ' + d.client_ip + ' (Truyền cao tốc)';
                        }

                        if (!isConnected) {
                            isConnected = true;
                            camImg.src = getFeedUrl();
                        }
                    } else {
                        connBadge.className = 'conn-bar conn-offline';
                        if (d.tcp_lan_ready === false) {
                            connBadge.innerText = '⚠️ TCP 5001 chỉ mở 127.0.0.1 — Hãy chạy run_server.bat hoặc nạp lại code!';
                        } else {
                            connBadge.innerText = '🟡 Đang dò tìm & kết nối camera ESP32-S3...';
                        }
                        imgBox.className = 'img-box';
                        isConnected = false;
                        clientInfo.innerText = (d.tcp_lan_ready === false)
                            ? 'Cảnh báo: Server đang chạy nội bộ (127.0.0.1:5001), ESP32-S3 trên Wi-Fi không thể kết nối!'
                            : 'Camera IP: Đang kết nối...';
                    }

                    if (typeof d.epoch === 'number' && d.epoch >= activeEpoch) {
                        activeEpoch = d.epoch;
                        document.getElementById('cs').innerText = d.cs;
                        document.getElementById('cn').innerText = d.cn;
                        document.getElementById('ts').innerText = d.ts;
                        document.getElementById('tn').innerText = d.tn;
                        if (d.fps !== undefined && d.connected) {
                            document.getElementById('cam_fps').innerText = Number(d.fps).toFixed(1);
                        } else if (!d.connected) {
                            document.getElementById('cam_fps').innerText = "--";
                        }
                        if (d.stream_fps !== undefined && d.connected) {
                            document.getElementById('web_fps').innerText = Number(d.stream_fps).toFixed(1);
                        } else if (d.fps !== undefined && d.connected) {
                            document.getElementById('web_fps').innerText = Number(d.fps).toFixed(1);
                        } else if (!d.connected) {
                            document.getElementById('web_fps').innerText = "--";
                        }
                    }

                    if (d.ai_time_ms !== undefined && d.connected) {
                        const aiEl = document.getElementById('ai_time');
                        const aiBadge = document.getElementById('ai_badge');
                        aiEl.innerText = d.ai_time_ms;
                        if (d.ai_time_ms > 0 && d.ai_time_ms < 500) {
                            aiBadge.style.color = '#4ade80';
                            aiBadge.style.borderColor = 'rgba(74, 222, 128, 0.4)';
                        } else if (d.ai_time_ms === 0) {
                            aiBadge.style.color = '#38bdf8';
                            aiBadge.style.borderColor = 'rgba(56, 189, 248, 0.4)';
                        } else {
                            aiBadge.style.color = '#f87171';
                            aiBadge.style.borderColor = 'rgba(248, 113, 113, 0.4)';
                        }
                    } else {
                        document.getElementById('ai_time').innerText = "--";
                    }

                    if (d.frame_age_ms !== undefined && d.connected) {
                        document.getElementById('stream_lat').innerText = d.frame_age_ms;
                        if (d.frame_age_ms > 8000) {
                            stallCount++;
                            if (stallCount >= 15) {
                                stallCount = 0;
                                camImg.src = getFeedUrl();
                            }
                        } else {
                            stallCount = 0;
                        }
                    } else {
                        document.getElementById('stream_lat').innerText = "--";
                    }

                    // TỐI ƯU HÓA DOM: Chỉ cập nhật bảng sự kiện khi có latest_event_id thay đổi
                    if (d.latest_event_id !== undefined && d.latest_event_id !== lastRenderedEventId) {
                        lastRenderedEventId = d.latest_event_id;
                        renderRealtimeTable(d.realtime_events);
                    } else if (d.realtime_events && d.realtime_events.length === 0 && lastRenderedEventId !== 0) {
                        lastRenderedEventId = 0;
                        renderRealtimeTable([]);
                    }

                    // Chỉ cập nhật bảng phiên khi có phiên mới (so sánh ID phiên thay vì độ dài danh sách)
                    if (d.latest_session_id !== undefined && d.latest_session_id !== lastRenderedSessionId) {
                        lastRenderedSessionId = d.latest_session_id;
                        renderSessionTable(d.session_history);
                    } else if (d.session_history && d.session_history.length === 0 && lastRenderedSessionId !== 0) {
                        lastRenderedSessionId = 0;
                        renderSessionTable([]);
                    }
                })
                .catch(() => {})
                .finally(() => {
                    isPollingStatus = false;
                    setTimeout(pollStatusLoop, authRejected ? 2000 : 100);
                });
        }
        pollStatusLoop();

        // Xử lý Reset bộ đếm
        function handleReset() {
            isResetting = true;
            authRejected = false;

            authFetch('/reset', { method: 'POST' })
                .then(r => {
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.json();
                })
                .then(data => {
                    if (typeof data.epoch === 'number') {
                        activeEpoch = data.epoch;
                    }
                    document.getElementById('cs').innerText = 0;
                    document.getElementById('cn').innerText = 0;
                    document.getElementById('ts').innerText = 0;
                    document.getElementById('tn').innerText = 0;
                    lastRenderedEventId = -1;
                    lastRenderedSessionId = -1;
                    setTimeout(() => {
                        isResetting = false;
                    }, 500);
                })
                .catch(err => {
                    isResetting = false;
                    alert("Không thể Reset bộ đếm (" + err.message + ")");
                });
        }

        // Xử lý Xóa lịch sử
        function handleClearHistory() {
            if (!confirm("Bạn có chắc chắn muốn xóa toàn bộ lịch sử đếm không?")) return;
            authRejected = false;
            authFetch('/clear_history', { method: 'POST' })
                .then(r => {
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.json();
                })
                .then(() => {
                    lastRenderedEventId = -1;
                    lastRenderedSessionId = -1;
                    renderRealtimeTable([]);
                    renderSessionTable([]);
                })
                .catch(err => {
                    alert("Lỗi khi xóa lịch sử: " + err);
                });
        }

        // Xử lý Tải file Excel CSV (dùng fetch + X-Auth-Token header để không lộ token trên URL khi có token)
        function handleExportCSV() {
            if (!authToken) {
                window.location.href = '/export_csv';
                return;
            }
            authFetch('/export_csv')
                .then(r => {
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    return r.blob();
                })
                .then(blob => {
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'lich_su_dem_ai.csv';
                    a.click();
                    setTimeout(() => URL.revokeObjectURL(url), 1000);
                })
                .catch(err => alert("Lỗi khi xuất CSV: " + err.message));
        }
    </script>
</body>
</html>
"""

class BufferedSocketReader:
    """Bộ đệm đọc socket an toàn: hỗ trợ đọc dòng xác thực và đọc chính xác n bytes không mất dữ liệu."""
    def __init__(self, sock):
        self.sock = sock
        self.buf = bytearray()

    def read_exact(self, n):
        while len(self.buf) < n:
            try:
                chunk = self.sock.recv(max(4096, n - len(self.buf)))
                if not chunk:
                    return None
                self.buf.extend(chunk)
            except (socket.timeout, TimeoutError):
                return None
            except Exception:
                return None
        res = bytes(self.buf[:n])
        del self.buf[:n]
        return res

    def read_line(self, max_len=256):
        while b'\n' not in self.buf:
            if len(self.buf) >= max_len:
                return None
            try:
                chunk = self.sock.recv(256)
                if not chunk:
                    return None
                self.buf.extend(chunk)
            except (socket.timeout, TimeoutError):
                return None
            except Exception:
                return None
        idx = self.buf.index(b'\n')
        line = self.buf[:idx].decode('utf-8', errors='ignore').strip()
        del self.buf[:idx+1]
        return line

    def peek(self, n):
        while len(self.buf) < n:
            try:
                chunk = self.sock.recv(max(256, n - len(self.buf)))
                if not chunk:
                    break
                self.buf.extend(chunk)
            except Exception:
                break
        return bytes(self.buf[:n])

def recv_exact(sock, n):
    """Đọc chính xác n bytes từ socket TCP (xử lý an toàn phân mảnh mạng)"""
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        except (socket.timeout, TimeoutError):
            return None
        except Exception:
            return None
    return bytes(buf)

# ----- LUỒNG DÒ TÌM TỰ ĐỘNG UDP (PORT 5002) -----
def udp_discovery_worker():
    best_ip = get_best_server_ip()
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    try:
        udp_sock.bind(('0.0.0.0', 5002))
    except Exception as e:
        print(f"[UDP Discovery] Không thể bind port 5002: {e}", flush=True)
        return

    print(f"[UDP Discovery] Đang lắng nghe broadcast tìm Server tại port 5002 (Server IP: {best_ip})...", flush=True)

    def beacon_loop():
        beacon_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        beacon_sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while True:
            try:
                srv_ip = get_best_server_ip()
                sig = hashlib.sha256(f"{srv_ip}:{TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()[:16]
                msg = f"ESP32_SERVER_BEACON|5001|{srv_ip}|{sig}".encode('utf-8')
                beacon_sock.sendto(msg, ('255.255.255.255', 5002))
            except Exception:
                pass
            time.sleep(1.5)

    threading.Thread(target=beacon_loop, daemon=True).start()

    while True:
        try:
            data, addr = udp_sock.recvfrom(512)
            if b"DISCOVER_ESP32_SERVER" in data:
                server_ip = get_best_server_ip(client_ip=addr[0])
                sig = hashlib.sha256(f"{server_ip}:{TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()[:16]
                reply = f"ESP32_SERVER_ANNOUNCE|5001|{server_ip}|{sig}".encode('utf-8')
                udp_sock.sendto(reply, addr)
                print(f"[UDP Discovery] ESP32 từ {addr[0]} đã tìm thấy Server -> Phản hồi IP: {server_ip}", flush=True)
        except Exception:
            time.sleep(0.1)

# ----- LUỒNG NHẬN DỮ LIỆU TCP CAO TỐC (PORT 5001) -----
def stream_client_handler(conn, addr):
    global latest_frame, latest_frame_time, current_data, server_epoch, esp32_connected
    global frame_generation, esp32_client_ip, server_measured_fps, active_stream_conn

    # 1. Cấu hình Socket và timeout kiểm tra ban đầu
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 131072)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 131072)
        conn.settimeout(2.5)

        # Tối ưu hóa gửi ACK tức thì trên Windows Winsock
        try:
            import ctypes
            from ctypes import wintypes
            ws2_32 = ctypes.windll.ws2_32
            SIO_TCP_SET_ACK_FREQUENCY = 0x98000017
            ack_freq = wintypes.DWORD(1)
            cb = wintypes.DWORD(0)
            ws2_32.WSAIoctl(conn.fileno(), SIO_TCP_SET_ACK_FREQUENCY, ctypes.byref(ack_freq), ctypes.sizeof(ack_freq), None, 0, ctypes.byref(cb), None, None)
        except Exception:
            pass

        HEADER_FMT = "<I6H3I"
        HEADER_SIZE = struct.calcsize(HEADER_FMT)

        reader = BufferedSocketReader(conn)

        # 2. XÁC THỰC THIẾT BỊ QUA TCP TOKEN & CHALLENGE-RESPONSE (CHỐNG NGHE LÉN TRÊN LAN)
        nonce = secrets.token_hex(16)
        try:
            conn.sendall(f"CHALLENGE:{nonce}\n".encode('utf-8'))
        except Exception:
            conn.close()
            return

        auth_line = reader.read_line(max_len=128)
        if not auth_line or not auth_line.startswith("AUTH:"):
            print(f"[TCP Stream] Từ chối kết nối từ {addr}: Thiếu hoặc sai định dạng dòng AUTH!", flush=True)
            conn.close()
            return

        provided = auth_line[5:].strip()
        expected_hash = hashlib.sha256(f"{nonce}:{TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()

        # CHỈ chấp nhận Challenge-Response Hash (tuyệt đối không chấp nhận token bản rõ để bảo vệ bí mật)
        is_hash_valid = secrets.compare_digest(provided.lower(), expected_hash.lower())

        if not is_hash_valid:
            print(f"[TCP Stream] Từ chối kết nối từ {addr}: Xác thực TCP thiết bị thất bại (hash phản hồi không hợp lệ)!", flush=True)
            conn.close()
            return

        # 3. XÁC MINH GÓI TIN ĐẦU TIÊN TRƯỚC KHI CHIẾM QUYỀN active_stream_conn
        # Ngăn chặn tuyệt đối việc thiết bị lạ quét cổng LAN làm ngắt luồng ESP32 đang hoạt động!
        first_hdr = reader.read_exact(HEADER_SIZE)
        if not first_hdr:
            conn.close()
            return

        magic, ep, cs, cn, fps_x10, ai_time_ms, ver, ts, tn, payload_len = struct.unpack(HEADER_FMT, first_hdr)
        if magic == MAGIC_V2:
            print(f"[TCP Stream] Từ chối kết nối từ {addr}: ESP32 sử dụng giao thức cũ (Protocol v2). Vui lòng nạp firmware mới (Protocol v3)!", flush=True)
            conn.close()
            return

        if magic != MAGIC_V3 or ver != PROTOCOL_VERSION:
            print(f"[TCP Stream] Từ chối kết nối từ {addr}: Header không hợp lệ (magic={hex(magic)}, ver={ver})", flush=True)
            conn.close()
            return

        if payload_len <= 0 or payload_len > 500000:
            print(f"[TCP Stream] Từ chối kết nối từ {addr}: Kích thước payload bất thường ({payload_len} bytes)", flush=True)
            conn.close()
            return

        first_payload = reader.read_exact(payload_len)
        if not first_payload:
            conn.close()
            return

        # 4. KẾT NỐI ĐÃ ĐƯỢC XÁC THỰC LÀ ESP32 HỢP LỆ -> CHUYỂN GIAO active_stream_conn
        with active_stream_lock:
            if active_stream_conn and active_stream_conn != conn:
                print(f"[TCP Stream] Nhận luồng mới hợp lệ từ {addr}. Đóng kết nối cũ để chuyển giao...", flush=True)
                try:
                    active_stream_conn.close()
                except Exception:
                    pass
            active_stream_conn = conn

        conn.settimeout(15.0)
        esp32_client_ip = addr[0]
        print(f"[TCP Stream v3] ESP32 đã kết nối và xác thực thành công: {addr}", flush=True)
        with frame_cond:
            esp32_connected = True
            frame_cond.notify_all()

        # Xử lý đồng bộ Epoch gói tin đầu tiên an toàn (chống xóa nhầm số đếm khi khởi động lại server
        # và tự động lưu phiên trước vào lịch sử nếu ESP32 vừa reset cứng về epoch=0, ts=0, tn=0)
        ack_to_send = None
        with data_lock:
            if ep >= server_epoch:
                # ESP32 có epoch >= server_epoch: Đồng bộ server theo ESP32, KHÔNG reset ESP32
                server_epoch = ep
            else:
                # Nếu ESP32 vừa khởi động lại phần cứng (ep=0, ts=0, tn=0) trong khi server còn số đếm chưa lưu
                if ep == 0 and ts == 0 and tn == 0 and (current_data.get("ts", 0) > 0 or current_data.get("tn", 0) > 0):
                    record_current_session_to_history()
                    current_data["ts"] = 0
                    current_data["tn"] = 0
                    save_server_state()
                # ep < server_epoch: Gửi ACK đồng bộ epoch mới về ESP32
                ack_to_send = struct.pack("<I", (0x55AA << 16) | (server_epoch & 0xFFFF))

        if ack_to_send is not None:
            try:
                conn.sendall(ack_to_send)
            except Exception:
                return

        with frame_cond:
            latest_frame = first_payload
            latest_frame_time = time.time()
            frame_generation += 1
            if (server_epoch & 0xFFFF) == (ep & 0xFFFF):
                # Chỉ kiểm tra sự kiện nếu đã có baseline (tránh đột biến giả khi server khởi động lại mà ESP32 đã có số đếm tích lũy)
                if current_data.get("ts", 0) > 0 or current_data.get("tn", 0) > 0 or (ts == 0 and tn == 0):
                    check_and_record_event(ts, tn)
            current_data = {
                "cs": cs if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else 0,
                "cn": cn if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else 0,
                "ts": ts if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else current_data.get("ts", 0),
                "tn": tn if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else current_data.get("tn", 0),
                "fps": fps_x10 / 10.0,
                "ai_time_ms": ai_time_ms,
                "epoch": server_epoch
            }
            if (server_epoch & 0xFFFF) == (ep & 0xFFFF):
                save_server_state()
            frame_cond.notify_all()

        rx_count = 1
        last_rx = time.time()

        # 5. VÒNG LẶP TIẾP NHẬN CÁC KHUNG HÌNH TIẾP THEO
        while active_stream_conn == conn:
            hdr_bytes = reader.read_exact(HEADER_SIZE)
            if not hdr_bytes:
                break

            magic, ep, cs, cn, fps_x10, ai_time_ms, ver, ts, tn, payload_len = struct.unpack(HEADER_FMT, hdr_bytes)
            if magic != MAGIC_V3 or ver != PROTOCOL_VERSION:
                print(f"[TCP Stream] Gói tin không hợp lệ giữa chừng từ {addr}: magic={hex(magic)}, ver={ver}", flush=True)
                break

            if payload_len <= 0 or payload_len > 500000:
                print(f"[TCP Stream] Kích thước payload bất thường ({payload_len} bytes)", flush=True)
                break

            payload = reader.read_exact(payload_len)
            if not payload:
                break

            # Đồng bộ Epoch khi có lệnh Reset (đọc server_epoch an toàn dưới data_lock)
            ack_packet = None
            with data_lock:
                if (server_epoch & 0xFFFF) != (ep & 0xFFFF):
                    ack_packet = struct.pack("<I", (0x55AA << 16) | (server_epoch & 0xFFFF))
            if ack_packet is not None:
                try:
                    conn.sendall(ack_packet)
                except Exception:
                    break

            fps_val = fps_x10 / 10.0
            jpg_bytes = payload

            # Ghi nhận trạng thái và bắt sự kiện đếm thời gian thực trong frame_cond
            with frame_cond:
                latest_frame = jpg_bytes
                latest_frame_time = time.time()
                frame_generation += 1

                # Chỉ kiểm tra và ghi sự kiện khi cùng Epoch (tránh ghi nhầm số cũ trước Reset)
                event_recorded = False
                if (server_epoch & 0xFFFF) == (ep & 0xFFFF):
                    event_recorded = check_and_record_event(ts, tn)

                current_data = {
                    "cs": cs if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else 0,
                    "cn": cn if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else 0,
                    "ts": ts if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else current_data.get("ts", 0),
                    "tn": tn if (server_epoch & 0xFFFF) == (ep & 0xFFFF) else current_data.get("tn", 0),
                    "fps": fps_val,
                    "ai_time_ms": ai_time_ms,
                    "epoch": server_epoch
                }
                # Lưu trạng thái đếm bền vững ngay sau khi đã cập nhật số đếm mới nhất vào current_data
                if event_recorded:
                    save_server_state()
                frame_cond.notify_all()

            rx_count += 1
            now_t = time.time()
            if now_t - last_rx >= 1.0:
                rx_fps = rx_count / (now_t - last_rx)
                server_measured_fps = round(rx_fps, 1)
                print(f"[Server RX] FPS: {rx_fps:.1f} | size: {payload_len} B | Gen: {frame_generation} | Screws: {ts} | Nuts: {tn}", flush=True)
                rx_count = 0
                last_rx = now_t

    except Exception as e:
        print(f"[TCP Stream] Ngoại lệ client {addr}: {e}", flush=True)
    finally:
        try:
            conn.close()
        except Exception:
            pass
        with active_stream_lock:
            if active_stream_conn == conn:
                active_stream_conn = None
                with frame_cond:
                    esp32_connected = False
                    frame_cond.notify_all()
        print(f"[TCP Stream] Đã đóng kết nối cho {addr}", flush=True)

def tcp_stream_worker():
    """Luồng nhận dữ liệu TCP (Port 5001) từ ESP32-S3 đa luồng handover tức thời"""
    global tcp_server_ready, tcp_bind_error
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server_sock.bind((TCP_BIND_HOST, 5001))
        server_sock.listen(5)
        with data_lock:
            tcp_server_ready = True
            tcp_bind_error = ""
        print(f"[TCP Stream] Server đang lắng nghe tại {TCP_BIND_HOST}:5001 (Giao thức {PROTOCOL_NAME}, mục tiêu 20-30 FPS)...", flush=True)
    except Exception as e:
        with data_lock:
            tcp_server_ready = False
            tcp_bind_error = str(e)
        print(f"[TCP Stream] LỖI BIND CỔNG {TCP_BIND_HOST}:5001: {e}", flush=True)
        return

    while True:
        try:
            conn, addr = server_sock.accept()

            # Giới hạn số handler TCP đồng thời (chống tràn tài nguyên / cạn kiệt thread)
            if not active_handlers_sem.acquire(blocking=False):
                print(f"[TCP Stream] Đạt giới hạn kết nối đồng thời ({MAX_CONCURRENT_TCP_CLIENTS}). Từ chối {addr}", flush=True)
                try:
                    conn.close()
                except Exception:
                    pass
                continue

            def _handler_wrapper(c, a):
                try:
                    stream_client_handler(c, a)
                finally:
                    active_handlers_sem.release()

            threading.Thread(target=_handler_wrapper, args=(conn, addr), daemon=True).start()
        except Exception:
            time.sleep(0.1)

def generate_mjpeg_stream():
    """Phát luồng MJPEG mượt mà thời gian thực tới trình duyệt - Giữ kết nối ổn định, không nháy placeholder khi đang kết nối"""
    last_generation = -1
    last_sent_time = 0.0

    while True:
        with frame_cond:
            while frame_generation == last_generation:
                frame_cond.wait(timeout=0.05)
                now_wait = time.time()
                # Khi đang mất kết nối và frame đã quá cũ (> 6s), phát placeholder định kỳ
                if (not esp32_connected) and (latest_frame is None or (now_wait - latest_frame_time >= 6.0)):
                    break
                # Khi vẫn đang kết nối nhưng frame mới tạm chậm, giữ nguyên khung hình cuối (heartbeat mỗi 1.5s) để trình duyệt không bao giờ ngắt luồng
                if esp32_connected and latest_frame is not None and (now_wait - last_sent_time >= 1.5):
                    break

            now = time.time()
            if latest_frame is not None and (esp32_connected or (now - latest_frame_time < 6.0)):
                frame = latest_frame
                is_placeholder = False
                last_generation = frame_generation
            else:
                frame = PLACEHOLDER_FRAME
                is_placeholder = True

        last_sent_time = time.time()
        if is_placeholder:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame)).encode('ascii') + b'\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.5)
        else:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame)).encode('ascii') + b'\r\n\r\n' + frame + b'\r\n')

# ----- HỖ TRỢ CORS AN TOÀN CHO DASHBOARD CLOUDFLARE (PAGES / WORKERS) -----

def is_allowed_cors_origin(origin):
    """Chỉ cho phép CORS từ tên miền Cloudflare của dự án hoặc CORS_ALLOWED_ORIGIN cấu hình rõ."""
    if not origin:
        return False
    extra = [o.strip().rstrip("/") for o in os.environ.get("CORS_ALLOWED_ORIGIN", "").split(",") if o.strip()]
    norm_origin = origin.strip().rstrip("/")
    if norm_origin in extra:
        return True
    try:
        parsed = urlparse(norm_origin)
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host == "mo-hinh-dem-va-phan-loai.pages.dev" or host.endswith(".mo-hinh-dem-va-phan-loai.pages.dev"):
        return True
    if host == "mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev":
        return True
    return False


@app.before_request
def handle_cors_preflight():
    if request.method == "OPTIONS":
        origin = request.headers.get("Origin", "")
        if is_allowed_cors_origin(origin):
            resp = Response("", status=204)
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Auth-Token, X-API-Key, Authorization"
            resp.headers["Access-Control-Max-Age"] = "600"
            resp.headers["Vary"] = "Origin"
            return resp
    return None


@app.after_request
def attach_cors_headers(response):
    origin = request.headers.get("Origin", "")
    if is_allowed_cors_origin(origin):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Auth-Token, X-API-Key, Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Vary"] = "Origin"
    return response

# ----- CÁC ROUTE WEB & API -----

@app.route('/')
def index():
    server_ips = ", ".join(get_local_ips())
    return render_template_string(INDEX_HTML, server_ips=server_ips)

@app.route('/upload', methods=['POST'])
@require_auth
def upload():
    """Endpoint tương thích ngược qua HTTP POST"""
    global latest_frame, latest_frame_time, current_data, server_epoch, esp32_connected, frame_generation

    payload = request.data
    if not payload or len(payload) > 500000:
        return jsonify({"error": "Invalid payload size"}), 400

    client_epoch = request.args.get('epoch', default=0, type=int)
    cs = max(0, request.args.get('cs', default=0, type=int))
    cn = max(0, request.args.get('cn', default=0, type=int))
    ts = max(0, request.args.get('ts', default=0, type=int))
    tn = max(0, request.args.get('tn', default=0, type=int))

    with frame_cond:
        latest_frame = payload
        latest_frame_time = time.time()
        frame_generation += 1
        esp32_connected = True

        if client_epoch >= server_epoch:
            server_epoch = client_epoch
            event_recorded = check_and_record_event(ts, tn)
            current_data.update({"cs": cs, "cn": cn, "ts": ts, "tn": tn, "epoch": server_epoch})
            if event_recorded:
                save_server_state()
            should_reset = False
        else:
            should_reset = True

        resp_epoch = server_epoch
        frame_cond.notify_all()

    return jsonify({"status": "ok", "reset": should_reset, "epoch": resp_epoch}), 200

@app.route('/snapshot')
def snapshot():
    if SERVER_AUTH_TOKEN and not is_request_authenticated():
        return jsonify({"error": "Unauthorized"}), 401
    with data_lock:
        frame_bytes = latest_frame if latest_frame is not None else PLACEHOLDER_FRAME
    resp = Response(frame_bytes, mimetype='image/jpeg')
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp

@app.route('/video_feed')
def video_feed():
    if SERVER_AUTH_TOKEN and not is_request_authenticated():
        return Response("Unauthorized", status=401)
    resp = Response(generate_mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp

@app.route('/status')
def status():
    if SERVER_AUTH_TOKEN and not is_request_authenticated():
        return jsonify({"error": "Unauthorized"}), 401
    with data_lock:
        age_ms = None if latest_frame is None else int((time.time() - latest_frame_time) * 1000)
        # Lấy tối đa 30 sự kiện đếm gần nhất cho giao diện web
        recent_events = list(itertools.islice(realtime_events, 0, 30))
        all_sessions = list(session_history)

        return jsonify({
            **current_data,
            "stream_fps": server_measured_fps,
            "epoch": server_epoch,
            "connected": esp32_connected,
            "client_ip": esp32_client_ip,
            "tcp_bind_host": TCP_BIND_HOST,
            "tcp_lan_ready": bool(tcp_server_ready and is_tcp_on_lan),
            "frame_age_ms": age_ms,
            "ai_time_ms": current_data.get("ai_time_ms", 0),
            "latest_event_id": event_id_counter,
            "latest_session_id": session_id_counter,
            "realtime_events": recent_events,
            "session_history": all_sessions
        })

@app.route('/health')
def health():
    with data_lock:
        age_ms = None if latest_frame is None else int((time.time() - latest_frame_time) * 1000)
        status_code = 200 if tcp_server_ready else 503
        return jsonify({
            "service": "esp32-screw-counter",
            "protocol": PROTOCOL_NAME,
            "server_mtime": SERVER_SCRIPT_MTIME,
            "tcp_ready": tcp_server_ready,
            "tcp_bind_host": TCP_BIND_HOST,
            "tcp_lan_ready": bool(tcp_server_ready and is_tcp_on_lan),
            "tcp_port": 5001 if tcp_server_ready else None,
            "tcp_error": tcp_bind_error if not tcp_server_ready else None,
            "frame_received": latest_frame is not None,
            "frame_age_ms": age_ms,
            "ai_time_ms": current_data.get("ai_time_ms", 0),
            "connected": esp32_connected,
            "fps": current_data.get("fps", 0.0),
            "frame_generation": frame_generation,
            "auth_required": bool(SERVER_AUTH_TOKEN)
        }), status_code

@app.route('/reset', methods=['POST', 'GET'])
@require_auth
def reset():
    """Reset bộ đếm và lưu tổng kết phiên vào session_history bền vững (ưu tiên POST, chặn cross-site GET CSRF)"""
    global server_epoch, current_data
    if request.method == 'GET' and request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
        return jsonify({"error": "Forbidden", "message": "Cross-site GET /reset is blocked (use POST)"}), 403
    with frame_cond:
        record_current_session_to_history()
        server_epoch += 1
        current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": current_data.get("fps", 0.0), "ai_time_ms": 0, "epoch": server_epoch}
        save_server_state()
        resp_epoch = server_epoch
        frame_cond.notify_all()

    return jsonify({"status": "ok", "epoch": resp_epoch}), 200

@app.route('/clear_history', methods=['POST'])
@require_auth
def clear_history():
    """Xóa sạch toàn bộ lịch sử sự kiện và lịch sử phiên đếm (cả trong RAM và các file lưu trữ)"""
    global event_id_counter, session_id_counter, session_start_dt
    with data_lock:
        realtime_events.clear()
        session_history.clear()
        event_id_counter = 0
        session_id_counter = 0
        session_start_dt = datetime.datetime.now()
        save_session_history()
        save_server_state()
        with file_io_lock:
            if EVENTS_FILE.exists():
                try:
                    EVENTS_FILE.unlink()
                except Exception:
                    pass
    return jsonify({"status": "ok", "message": "Đã xóa toàn bộ lịch sử thành công"}), 200

@app.route('/export_csv', methods=['GET'])
def export_csv():
    """Xuất toàn bộ lịch sử đếm thời gian thực ra file CSV dạng streaming chuẩn UTF-8 BOM, không tải toàn bộ vào RAM."""
    if SERVER_AUTH_TOKEN and not is_request_authenticated():
        return jsonify({"error": "Unauthorized"}), 401

    def generate_csv_stream():
        # Header UTF-8 BOM
        header_buf = io.StringIO()
        header_buf.write('\ufeff')
        writer = csv.writer(header_buf)
        writer.writerow([
            "ID",
            "Thời gian",
            "Đối tượng vừa đếm",
            "+Screws (Ốc)",
            "+Nuts (Tán)",
            "Tổng Screws",
            "Tổng Nuts",
            "Tổng cộng tất cả"
        ])
        yield header_buf.getvalue().encode('utf-8')

        # Nếu có tệp EVENTS_FILE, đọc theo từng dòng để không chiếm bộ nhớ RAM
        has_file_events = False
        if EVENTS_FILE.exists():
            try:
                with open(EVENTS_FILE, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        has_file_events = True
                        items = []
                        if ev.get("delta_s", 0) > 0:
                            items.append(f"+{ev['delta_s']} Screw(s)")
                        if ev.get("delta_n", 0) > 0:
                            items.append(f"+{ev['delta_n']} Nut(s)")
                        label = ", ".join(items) if items else "Không đổi"

                        row_buf = io.StringIO()
                        row_writer = csv.writer(row_buf)
                        row_writer.writerow([
                            ev.get("id", ""),
                            ev.get("time", ""),
                            label,
                            ev.get("delta_s", 0),
                            ev.get("delta_n", 0),
                            ev.get("total_s", 0),
                            ev.get("total_n", 0),
                            ev.get("total_all", 0)
                        ])
                        yield row_buf.getvalue().encode('utf-8')
            except Exception as e:
                print(f"[Xuất CSV] Lỗi streaming {EVENTS_FILE.name}: {e}", flush=True)

        # Nếu không có tệp hoặc tệp rỗng, lấy từ hàng đợi realtime_events trong RAM
        if not has_file_events:
            with data_lock:
                ram_events = sorted(list(realtime_events), key=lambda x: x.get("id", 0))
            for ev in ram_events:
                items = []
                if ev.get("delta_s", 0) > 0:
                    items.append(f"+{ev['delta_s']} Screw(s)")
                if ev.get("delta_n", 0) > 0:
                    items.append(f"+{ev['delta_n']} Nut(s)")
                label = ", ".join(items) if items else "Không đổi"

                row_buf = io.StringIO()
                row_writer = csv.writer(row_buf)
                row_writer.writerow([
                    ev.get("id", ""),
                    ev.get("time", ""),
                    label,
                    ev.get("delta_s", 0),
                    ev.get("delta_n", 0),
                    ev.get("total_s", 0),
                    ev.get("total_n", 0),
                    ev.get("total_all", 0)
                ])
                yield row_buf.getvalue().encode('utf-8')

    filename = f"lich_su_dem_ai_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        stream_with_context(generate_csv_stream()),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

if __name__ == '__main__':
    # 1. Chỉ khởi chạy luồng UDP Auto-Discovery (Port 5002) khi mở cổng TCP ra mạng LAN
    if is_tcp_on_lan:
        udp_thread = threading.Thread(target=udp_discovery_worker, daemon=True)
        udp_thread.start()
    else:
        print("=" * 72, flush=True)
        print("[CẢNH BÁO] TCP 5001 đang chỉ lắng nghe nội bộ (127.0.0.1) & tắt UDP Discovery!", flush=True)
        print("           ESP32-S3 qua Wi-Fi/Hotspot sẽ KHÔNG THỂ kết nối tới server này.", flush=True)
        print("           Hãy chạy run_server.bat (hoặc đặt TCP_BIND_HOST=0.0.0.0 & ALLOW_INSECURE_DEFAULT_PSK=1).", flush=True)
        print("=" * 72, flush=True)

    # 2. Khởi chạy luồng TCP Stream chuyên dụng (Port 5001)
    tcp_thread = threading.Thread(target=tcp_stream_worker, daemon=True)
    tcp_thread.start()

    # 3. Chạy Web Flask Server trên cấu hình host và cổng 5000
    print(f"[Web Server] Khoi chay tai http://{SERVER_BIND_HOST}:5000/", flush=True)
    if SERVER_AUTH_TOKEN:
        print("[Web Server] CHE DO XAC THUC DANG BAT (SERVER_AUTH_TOKEN da duoc thiet lap)", flush=True)
    app.run(host=SERVER_BIND_HOST, port=5000, debug=False, threaded=True)
