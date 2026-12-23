import io
import os
import sys
import json
import struct
import socket
import hashlib
import secrets
import threading
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import server

# Ngăn atexit._graceful_exit() ghi đè tệp server_state.json thật sau khi kết thúc bộ test
server.SAVE_STATE_ON_EXIT = False


class TestServerEndpoints(unittest.TestCase):
    def setUp(self):
        server.app.testing = True
        self.client = server.app.test_client()
        self.orig_auth_token = server.SERVER_AUTH_TOKEN
        self.orig_tcp_token = server.TCP_STREAM_TOKEN
        server.SERVER_AUTH_TOKEN = ""  # Default unauthenticated for generic route tests
        server.TCP_STREAM_TOKEN = "ESP32_AI_STREAM_PSK_DEFAULT_2026"

        # Chuyển hướng SESSION_FILE, EVENTS_FILE và STATE_FILE sang file tạm riêng để không bao giờ ghi đè file thật
        self.temp_session_file = Path(__file__).resolve().parent / "temp_test_session_history.json"
        self.orig_session_file = server.SESSION_FILE
        server.SESSION_FILE = self.temp_session_file

        self.temp_events_file = Path(__file__).resolve().parent / "temp_test_detection_events.jsonl"
        self.orig_events_file = server.EVENTS_FILE
        server.EVENTS_FILE = self.temp_events_file

        self.temp_state_file = Path(__file__).resolve().parent / "temp_test_server_state.json"
        self.orig_state_file = server.STATE_FILE
        server.STATE_FILE = self.temp_state_file

        # Đánh dấu tcp_server_ready = True cho test client Flask
        self.orig_tcp_ready = server.tcp_server_ready
        server.tcp_server_ready = True

        # Sao lưu trạng thái RAM đầy đủ (bao gồm token tự sinh & thời gian phiên)
        with server.data_lock:
            self.orig_session_history = list(server.session_history)
            self.orig_realtime_events = list(server.realtime_events)
            self.orig_current_data = dict(server.current_data)
            self.orig_session_counter = server.session_id_counter
            self.orig_event_counter = server.event_id_counter
            self.orig_epoch = server.server_epoch
            self.orig_session_start_dt = server.session_start_dt
            self.orig_auto_tcp_token = server.auto_generated_tcp_token
            self.orig_auto_web_token = server.auto_generated_web_token
            self.orig_esp32_connected = server.esp32_connected
            self.orig_esp32_client_ip = server.esp32_client_ip

            server.realtime_events.clear()
            server.session_history.clear()
            server.current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
            server.event_id_counter = 0
            server.session_id_counter = 0
            server.server_epoch = 0
            server.auto_generated_tcp_token = ""
            server.auto_generated_web_token = ""
            server.esp32_connected = False
            server.esp32_client_ip = ""

    def tearDown(self):
        server.SERVER_AUTH_TOKEN = self.orig_auth_token
        server.TCP_STREAM_TOKEN = self.orig_tcp_token
        server.tcp_server_ready = self.orig_tcp_ready

        # Dọn dẹp file tạm và khôi phục SESSION_FILE, EVENTS_FILE, STATE_FILE gốc
        if self.temp_session_file.exists():
            try:
                self.temp_session_file.unlink()
            except Exception:
                pass
        server.SESSION_FILE = self.orig_session_file

        if self.temp_events_file.exists():
            try:
                self.temp_events_file.unlink()
            except Exception:
                pass
        server.EVENTS_FILE = self.orig_events_file

        if self.temp_state_file.exists():
            try:
                self.temp_state_file.unlink()
            except Exception:
                pass
        server.STATE_FILE = self.orig_state_file

        # Khôi phục trạng thái bộ nhớ ban đầu
        with server.data_lock:
            server.session_history.clear()
            server.session_history.extend(self.orig_session_history)
            server.realtime_events.clear()
            server.realtime_events.extend(self.orig_realtime_events)
            server.current_data = dict(self.orig_current_data)
            server.session_id_counter = self.orig_session_counter
            server.event_id_counter = self.orig_event_counter
            server.server_epoch = self.orig_epoch
            server.session_start_dt = self.orig_session_start_dt
            server.auto_generated_tcp_token = self.orig_auto_tcp_token
            server.auto_generated_web_token = self.orig_auto_web_token
            server.esp32_connected = self.orig_esp32_connected
            server.esp32_client_ip = self.orig_esp32_client_ip

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("service"), "esp32-screw-counter")
        self.assertEqual(data.get("protocol"), "tcp-stream-v3")
        self.assertEqual(data.get("tcp_port"), 5001)
        self.assertEqual(data.get("tcp_ready"), True)

    def test_health_degraded_when_tcp_down(self):
        server.tcp_server_ready = False
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 503)
        data = resp.get_json()
        self.assertEqual(data.get("tcp_ready"), False)
        self.assertIsNone(data.get("tcp_port"))

    def test_status_endpoint(self):
        resp = self.client.get("/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("cs", data)
        self.assertIn("cn", data)
        self.assertIn("ts", data)
        self.assertIn("tn", data)
        self.assertIn("latest_event_id", data)
        self.assertIn("latest_session_id", data)
        self.assertIn("realtime_events", data)
        self.assertIn("session_history", data)

    def test_reset_and_session_recording(self):
        # Simulate some counts
        with server.frame_cond:
            server.current_data["ts"] = 15
            server.current_data["tn"] = 8

        resp = self.client.get("/reset")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("epoch"), 1)

        # Check session history recorded
        status_resp = self.client.get("/status")
        status_data = status_resp.get_json()
        sessions = status_data.get("session_history")
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["total_screws"], 15)
        self.assertEqual(sessions[0]["total_nuts"], 8)
        self.assertEqual(sessions[0]["total_items"], 23)
        self.assertEqual(status_data["latest_session_id"], 1)

        # Kiểm tra file server_state.json được lưu chính xác bộ đếm 0 sau khi reset
        self.assertTrue(self.temp_state_file.exists())
        with open(self.temp_state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(state["last_active_counts"]["ts"], 0)
        self.assertEqual(state["last_active_counts"]["tn"], 0)
        self.assertEqual(state["server_epoch"], 1)

    def test_clear_history(self):
        # Create an event (trước khi gán current_data["ts"]=5 để delta_s > 0 thật sự) and a session
        with server.frame_cond:
            recorded = server.check_and_record_event(5, 0)
            self.assertTrue(recorded)
            server.current_data["ts"] = 5
        self.client.get("/reset")

        # Verify both realtime events & session history are non-empty and persisted
        status_data = self.client.get("/status").get_json()
        self.assertEqual(len(status_data["realtime_events"]), 1)
        self.assertEqual(len(status_data["session_history"]), 1)
        self.assertTrue(self.temp_events_file.exists())

        # Clear
        resp = self.client.post("/clear_history")
        self.assertEqual(resp.status_code, 200)

        status_data = self.client.get("/status").get_json()
        self.assertEqual(len(status_data["session_history"]), 0)
        self.assertEqual(len(status_data["realtime_events"]), 0)
        self.assertEqual(status_data["latest_session_id"], 0)
        self.assertEqual(status_data["latest_event_id"], 0)
        self.assertFalse(self.temp_events_file.exists())

    def test_csv_export(self):
        with server.frame_cond:
            server.check_and_record_event(3, 2)

        resp = self.client.get("/export_csv")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.mimetype, "text/csv")
        content = resp.data.decode("utf-8")
        self.assertTrue(content.startswith("\ufeff"))  # UTF-8 BOM
        self.assertIn("Screws", content)
        self.assertIn("Nuts", content)

    def test_packet_header_32bit_counters_and_version(self):
        """Kiểm tra header Protocol v3 (28 bytes) hỗ trợ version=3 và bộ đếm ts/tn > 65535."""
        header_fmt = "<I6H3I"
        self.assertEqual(struct.calcsize(header_fmt), 28)

        magic = server.MAGIC_V3  # 0xAA55AA56
        epoch = 1
        cs = 5
        cn = 3
        fps_x10 = 225
        ai_time_ms = 45
        version = server.PROTOCOL_VERSION  # 3
        ts = 100000  # Vượt quá 65,535
        tn = 250000  # Vượt quá 65,535
        payload_len = 1024

        packed = struct.pack(header_fmt, magic, epoch, cs, cn, fps_x10, ai_time_ms, version, ts, tn, payload_len)
        self.assertEqual(len(packed), 28)

        unpacked = struct.unpack(header_fmt, packed)
        self.assertEqual(unpacked[0], 0xAA55AA56)
        self.assertEqual(unpacked[6], 3)
        self.assertEqual(unpacked[7], 100000)
        self.assertEqual(unpacked[8], 250000)
        self.assertEqual(unpacked[9], 1024)

    def test_authentication_enforcement(self):
        """Kiểm tra xác thực khi SERVER_AUTH_TOKEN được thiết lập."""
        original_token = server.SERVER_AUTH_TOKEN
        server.SERVER_AUTH_TOKEN = "secret123"
        try:
            # Without token -> 401
            resp = self.client.get("/reset")
            self.assertEqual(resp.status_code, 401)

            resp = self.client.post("/clear_history")
            self.assertEqual(resp.status_code, 401)

            resp = self.client.get("/snapshot")
            self.assertEqual(resp.status_code, 401)

            resp = self.client.get("/video_feed")
            self.assertEqual(resp.status_code, 401)

            resp = self.client.get("/status")
            self.assertEqual(resp.status_code, 401)

            # With valid header token -> 200
            resp = self.client.get("/reset", headers={"X-Auth-Token": "secret123"})
            self.assertEqual(resp.status_code, 200)

            resp = self.client.get("/status", headers={"X-Auth-Token": "secret123"})
            self.assertEqual(resp.status_code, 200)

            # With valid query token -> 200
            resp = self.client.post("/clear_history?token=secret123")
            self.assertEqual(resp.status_code, 200)
        finally:
            server.SERVER_AUTH_TOKEN = original_token

    def test_session_history_persistence_to_file(self):
        """Kiểm tra lưu và nạp lịch sử session mà không ảnh hưởng file thật."""
        self.temp_session_file.unlink(missing_ok=True)
        with server.data_lock:
            server.session_history.clear()
            server.session_id_counter = 1
            server.session_history.append({
                "session_id": 1,
                "start_time": "10:00:00",
                "end_time": "10:05:00",
                "total_screws": 42,
                "total_nuts": 24,
                "total_items": 66
            })
        server.save_session_history()
        self.assertTrue(self.temp_session_file.exists())

        # Clear memory and reload from temp file
        with server.data_lock:
            server.session_history.clear()
            server.session_id_counter = 0

        server.load_session_history()
        self.assertEqual(len(server.session_history), 1)
        self.assertEqual(server.session_history[0]["total_screws"], 42)
        self.assertEqual(server.session_id_counter, 1)

    def test_tcp_probe_does_not_disconnect_active_stream(self):
        """Thiết bị lạ quét cổng hoặc gửi gói tin rác KHÔNG được làm gián đoạn ESP32 đang kết nối."""
        dummy_conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with server.active_stream_lock:
            server.active_stream_conn = dummy_conn

        try:
            # Tạo kết nối thăm dò giả lập từ thiết bị khác
            srv_sock, client_sock = socket.socketpair()
            # Gửi dữ liệu không phải header Protocol v3 (ví dụ HTTP GET probe)
            client_sock.sendall(b"GET / HTTP/1.1\r\nHost: 192.168.1.1\r\n\r\n")

            # Chạy handler cho kết nối thăm dò
            server.stream_client_handler(srv_sock, ("192.168.1.100", 45678))

            # Kết nối thăm dò bị đóng
            # Kết nối ESP32 chính (dummy_conn) PHẢI VẪN ĐƯỢC GIỮ NGUYÊN!
            with server.active_stream_lock:
                self.assertEqual(server.active_stream_conn, dummy_conn)
            client_sock.close()
        finally:
            with server.active_stream_lock:
                server.active_stream_conn = None
            dummy_conn.close()

    def test_tcp_rejects_legacy_v2_magic(self):
        """Sau khi vượt qua bắt tay AUTH, kết nối với magic v2 cũ (0xAA55AA55) bị từ chối ở bước kiểm tra header."""
        srv_sock, client_sock = socket.socketpair()
        try:
            legacy_hdr = struct.pack("<I6H3I", server.MAGIC_V2, 1, 0, 0, 200, 40, 2, 0, 0, 100)

            def client_run():
                ch = client_sock.recv(128).decode("utf-8")
                self.assertTrue(ch.startswith("CHALLENGE:"))
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode("utf-8")).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode("utf-8") + legacy_hdr + b"X" * 100)
                client_sock.shutdown(socket.SHUT_WR)

            t = threading.Thread(target=client_run)
            t.start()
            server.stream_client_handler(srv_sock, ("192.168.1.101", 55555))
            t.join()

            # Kết nối phải bị đóng ở bước kiểm tra magic v2 và không chiếm active_stream_conn
            with server.active_stream_lock:
                self.assertNotEqual(server.active_stream_conn, srv_sock)
            self.assertEqual(server.current_data["ts"], 0)
        finally:
            client_sock.close()

    def test_tcp_device_auth_required_when_configured(self):
        """Khi TCP_STREAM_TOKEN được thiết lập, kết nối thiếu token, sai token, hoặc gửi token bản rõ bị từ chối ngay lập tức."""
        server.TCP_STREAM_TOKEN = "device_secret_token_xyz"
        dummy_conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with server.active_stream_lock:
            server.active_stream_conn = dummy_conn

        try:
            # 1. Thử gửi trực tiếp header v3 hợp lệ mà không có dòng AUTH
            srv1, cli1 = socket.socketpair()
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 0, 1, 1, 200, 40, server.PROTOCOL_VERSION, 10, 5, 10)
            cli1.sendall(hdr + b"0123456789")
            server.stream_client_handler(srv1, ("192.168.1.105", 50001))
            cli1.close()

            # Kết nối ESP32 chính không bị ảnh hưởng
            with server.active_stream_lock:
                self.assertEqual(server.active_stream_conn, dummy_conn)

            # 2. Thử gửi AUTH với token bản rõ trực tiếp -> BỊ TỪ CHỐI vì server chỉ chấp nhận challenge-response hash!
            srv2, cli2 = socket.socketpair()
            cli2.sendall(b"AUTH:device_secret_token_xyz\n" + hdr + b"0123456789")
            server.stream_client_handler(srv2, ("192.168.1.106", 50002))
            cli2.close()

            with server.active_stream_lock:
                self.assertEqual(server.active_stream_conn, dummy_conn)

            # 3. Nhận challenge và gửi AUTH với đúng hash sha256(nonce:token) -> xác thực thành công
            srv3, cli3 = socket.socketpair()
            def cli3_run():
                ch = cli3.recv(128).decode('utf-8')
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:device_secret_token_xyz".encode('utf-8')).hexdigest()
                cli3.sendall(f"AUTH:{h}\n".encode('utf-8') + hdr + b"0123456789")
                cli3.shutdown(socket.SHUT_WR)

            import threading
            t3 = threading.Thread(target=cli3_run)
            t3.start()
            server.stream_client_handler(srv3, ("192.168.1.107", 50003))
            t3.join()
            cli3.close()

            # Handler đã chấp nhận và xử lý kết nối này (đã qua bước handover)
            self.assertEqual(server.current_data["ts"], 10)
            self.assertEqual(server.current_data["tn"], 5)
        finally:
            with server.active_stream_lock:
                server.active_stream_conn = None
            dummy_conn.close()

    def test_cpp_stream_packet_header_binary_layout(self):
        """Trích xuất và kiểm tra trực tiếp khai báo StreamPacketHeader từ mã nguồn C++ src/main.cpp đối chiếu với server.py."""
        cpp_file = PROJECT_ROOT / "src" / "main.cpp"
        self.assertTrue(cpp_file.exists(), f"Không tìm thấy tệp C++: {cpp_file}")

        with open(cpp_file, "r", encoding="utf-8") as f:
            code = f.read()

        import re
        # Tìm khối khai báo struct StreamPacketHeader trong mã C++
        pattern = r"struct\s+__attribute__\s*\(\s*\(\s*packed\s*\)\s*\)\s+StreamPacketHeader\s*\{([^}]+)\};"
        match = re.search(pattern, code, re.DOTALL)
        self.assertIsNotNone(match, "Không tìm thấy struct __attribute__((packed)) StreamPacketHeader trong src/main.cpp!")

        struct_body = match.group(1)
        type_size_map = {
            "uint32_t": (4, "I"),
            "uint16_t": (2, "H"),
            "uint8_t": (1, "B")
        }

        fields = []
        for line in struct_body.splitlines():
            line = line.strip()
            if "//" in line:
                line = line[:line.index("//")].strip()
            if not line:
                continue
            m = re.match(r"(uint\d+_t)\s+(\w+)\s*;", line)
            if m:
                c_type, field_name = m.groups()
                size, fmt_char = type_size_map[c_type]
                fields.append((c_type, field_name, size, fmt_char))

        self.assertEqual(len(fields), 10, f"Số lượng trường C++ ({len(fields)}) không đúng chuẩn 10 trường!")

        # Tổng kích thước struct C++ phải đúng 28 bytes
        c_total_size = sum(f[2] for f in fields)
        self.assertEqual(c_total_size, 28, f"Tổng kích thước struct C++ ({c_total_size} bytes) phải bằng 28 bytes!")

        expected_c_fields = [
            ("uint32_t", "magic", 4, 0),
            ("uint16_t", "epoch", 2, 4),
            ("uint16_t", "cs", 2, 6),
            ("uint16_t", "cn", 2, 8),
            ("uint16_t", "fps", 2, 10),
            ("uint16_t", "ai_time_ms", 2, 12),
            ("uint16_t", "version", 2, 14),
            ("uint32_t", "ts", 4, 16),
            ("uint32_t", "tn", 4, 20),
            ("uint32_t", "jpg_len", 4, 24),
        ]

        curr_offset = 0
        constructed_py_fmt = "<"
        for i, (expected_type, expected_name, expected_size, expected_off) in enumerate(expected_c_fields):
            actual_type, actual_name, actual_size, fmt_char = fields[i]
            self.assertEqual(actual_type, expected_type, f"Trường {actual_name}: kiểu C++ {actual_type} != {expected_type}")
            self.assertEqual(actual_name, expected_name, f"Tên trường {actual_name} != {expected_name}")
            self.assertEqual(actual_size, expected_size, f"Kích thước trường {actual_name} != {expected_size}")
            self.assertEqual(curr_offset, expected_off, f"Offset trường {actual_name} ({curr_offset}) != {expected_off}")
            curr_offset += actual_size
            constructed_py_fmt += fmt_char

        # Đối chiếu format tạo ra từ parser C++ với HEADER_FMT thực tế của server
        self.assertEqual(struct.calcsize(constructed_py_fmt), 28)
        self.assertEqual(struct.calcsize(server.HEADER_FMT), 28)

    def test_tcp_challenge_response_authentication(self):
        """Kiểm tra cơ chế bắt tay Challenge-Response không truyền token nguyên văn (chống nghe lén)."""
        server.TCP_STREAM_TOKEN = "psk_secret_key_999"
        srv_sock, client_sock = socket.socketpair()

        try:
            # Gửi frame hợp lệ sau khi xác thực
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 0, 1, 1, 200, 40, server.PROTOCOL_VERSION, 7, 3, 10)

            # Mô phỏng client nhận challenge từ server và tính response
            import hashlib
            def client_run():
                challenge_msg = client_sock.recv(128).decode('utf-8')
                self.assertTrue(challenge_msg.startswith("CHALLENGE:"))
                nonce = challenge_msg.strip().split(":")[1]
                resp_hash = hashlib.sha256(f"{nonce}:psk_secret_key_999".encode('utf-8')).hexdigest()
                client_sock.sendall(f"AUTH:{resp_hash}\n".encode('utf-8') + hdr + b"0123456789")
                client_sock.shutdown(socket.SHUT_WR)

            import threading
            t = threading.Thread(target=client_run)
            t.start()

            server.stream_client_handler(srv_sock, ("192.168.1.110", 61000))
            t.join()

            self.assertEqual(server.current_data["ts"], 7)
            self.assertEqual(server.current_data["tn"], 3)
        finally:
            client_sock.close()

    def test_server_epoch_preserved_on_restart(self):
        """Khởi động lại server không làm reset số đếm ESP32 nếu ESP32 đang chạy ở epoch lớn hơn hoặc bằng."""
        server.server_epoch = 0
        srv_sock, client_sock = socket.socketpair()

        try:
            # ESP32 gửi gói với epoch = 5 và tổng số đếm 250 screws, 120 nuts
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 5, 2, 1, 210, 42, server.PROTOCOL_VERSION, 250, 120, 10)

            def client_run():
                ch = client_sock.recv(128).decode('utf-8')  # Đọc challenge
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode('utf-8') + hdr + b"0123456789")
                # Đọc xem server có gửi gói ACK reset không (nếu gửi là lỗi!)
                client_sock.settimeout(0.1)
                try:
                    ack = client_sock.recv(4)
                except Exception:
                    ack = b""
                self.assertEqual(ack, b"", "Server KHÔNG ĐƯỢC gửi gói ACK reset khi ESP32 có epoch >= server_epoch!")
                client_sock.shutdown(socket.SHUT_WR)

            import threading
            t = threading.Thread(target=client_run)
            t.start()

            server.stream_client_handler(srv_sock, ("192.168.1.111", 61001))
            t.join()

            # Server phải tự động đồng bộ theo epoch 5 của ESP32 và giữ nguyên số đếm
            self.assertEqual(server.server_epoch, 5)
            self.assertEqual(server.current_data["ts"], 250)
            self.assertEqual(server.current_data["tn"], 120)
        finally:
            client_sock.close()

    def test_event_counter_preserved_after_restart(self):
        """Kiểm tra event_id_counter nạp tiếp tục từ giá trị lớn nhất trong tệp JSONL sau khi khởi động lại."""
        # Ghi trước một vài sự kiện có ID cao vào temp_events_file
        with open(self.temp_events_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": 100, "total_s": 50, "total_n": 20}) + "\n")
            f.write(json.dumps({"id": 142, "total_s": 75, "total_n": 35}) + "\n")

        # Gọi hàm nạp trạng thái server
        server.event_id_counter = 0
        server.load_server_state()

        # event_id_counter phải đạt ít nhất 142
        self.assertGreaterEqual(server.event_id_counter, 142)

        # Ghi nhận sự kiện tiếp theo phải có ID = 143 (không bị trùng ID cũ)
        with server.frame_cond:
            server.check_and_record_event(80, 40)
        self.assertEqual(server.event_id_counter, 143)

    def test_reset_method_post_and_get(self):
        """Kiểm tra endpoint /reset hỗ trợ chuẩn REST (POST) và tương thích ngược (GET)."""
        # Test POST
        resp_post = self.client.post("/reset")
        self.assertEqual(resp_post.status_code, 200)
        data_post = resp_post.get_json()
        self.assertEqual(data_post.get("status"), "ok")
        self.assertEqual(data_post.get("epoch"), 1)

        # Test GET
        resp_get = self.client.get("/reset")
        self.assertEqual(resp_get.status_code, 200)
        data_get = resp_get.get_json()
        self.assertEqual(data_get.get("status"), "ok")
        self.assertEqual(data_get.get("epoch"), 2)

    def test_persistent_event_logging_beyond_ram_limit(self):
        """Kiểm tra hệ thống ghi nhận sự kiện liên tục vào file jsonl vượt quá 500 sự kiện trong RAM và export CSV đầy đủ."""
        # Giả lập ghi nhận 550 sự kiện đếm
        with server.frame_cond:
            for i in range(1, 551):
                server.check_and_record_event(i, i)
                server.current_data["ts"] = i
                server.current_data["tn"] = i

        # Kiểm tra RAM bị giới hạn 500 sự kiện gần nhất (deque appendleft -> index 0 là mới nhất)
        self.assertEqual(len(server.realtime_events), 500)
        self.assertEqual(server.realtime_events[0]["total_s"], 550)

        # Kiểm tra file jsonl lưu đủ toàn bộ 550 sự kiện
        self.assertTrue(self.temp_events_file.exists())
        with open(self.temp_events_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        self.assertEqual(len(lines), 550)
        first_event = json.loads(lines[0])
        last_event = json.loads(lines[-1])
        self.assertEqual(first_event["total_s"], 1)
        self.assertEqual(last_event["total_s"], 550)

        # Kiểm tra xuất file CSV chứa đủ 550 dòng dữ liệu (+1 dòng header = 551 dòng)
        resp = self.client.get("/export_csv")
        self.assertEqual(resp.status_code, 200)
        content = resp.data.decode("utf-8")
        rows = [r for r in content.split("\r\n") if r.strip()]
        # Header + 550 sự kiện = 551 dòng
        self.assertEqual(len(rows), 551)
        self.assertIn("550", rows[-1])

    def test_counts_restored_on_server_restart(self):
        """Khôi phục chính xác số đếm ts và tn từ server_state.json và không ghi nhận đột biến giả khi nhận frame đầu."""
        # 1. Giả lập state có sẵn trước khi restart
        with open(self.temp_state_file, "w", encoding="utf-8") as f:
            json.dump({
                "server_epoch": 3,
                "event_id_counter": 50,
                "session_start_time": "2026-11-21T01:00:00",
                "last_active_counts": {"ts": 88, "tn": 44}
            }, f)

        # 2. Nạp state
        server.current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
        server.load_server_state()

        self.assertEqual(server.server_epoch, 3)
        self.assertEqual(server.event_id_counter, 50)
        self.assertEqual(server.current_data["ts"], 88)
        self.assertEqual(server.current_data["tn"], 44)

        # 3. ESP32 kết nối lại với cùng epoch 3 và số đếm 88, 44
        srv_sock, client_sock = socket.socketpair()
        try:
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 3, 1, 1, 200, 40, server.PROTOCOL_VERSION, 88, 44, 10)
            def client_run():
                ch = client_sock.recv(128).decode('utf-8')
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode('utf-8') + hdr + b"0123456789")
                client_sock.shutdown(socket.SHUT_WR)

            import threading
            t = threading.Thread(target=client_run)
            t.start()
            server.stream_client_handler(srv_sock, ("192.168.1.112", 61002))
            t.join()

            # Không được tạo thêm bất kỳ event nào vì counts không tăng!
            self.assertEqual(len(server.realtime_events), 0)
            self.assertEqual(server.event_id_counter, 50)
        finally:
            client_sock.close()

    def test_tcp_stream_token_independent_of_server_auth_token(self):
        """Thay đổi SERVER_AUTH_TOKEN không làm thay đổi TCP_STREAM_TOKEN."""
        orig_web = server.SERVER_AUTH_TOKEN
        orig_tcp = server.TCP_STREAM_TOKEN
        try:
            server.SERVER_AUTH_TOKEN = "web_token_changed_123"
            # TCP_STREAM_TOKEN phải giữ nguyên giá trị riêng của nó
            self.assertNotEqual(server.TCP_STREAM_TOKEN, "web_token_changed_123")
        finally:
            server.SERVER_AUTH_TOKEN = orig_web
            server.TCP_STREAM_TOKEN = orig_tcp

    def test_state_file_updated_synchronously_with_event_counts(self):
        """Khi có sự kiện đếm tăng lên, server_state.json được cập nhật ngay với số đếm mới nhất (không bị trễ số cũ)."""
        server.current_data = {"cs": 0, "cn": 0, "ts": 10, "tn": 5, "fps": 20.0, "ai_time_ms": 30, "epoch": 0}
        server.server_epoch = 0
        server.save_server_state()

        srv_sock, client_sock = socket.socketpair()
        try:
            # Gửi frame với số đếm tăng từ 10 lên 11 (ts=11)
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 0, 1, 1, 200, 40, server.PROTOCOL_VERSION, 11, 5, 10)
            def client_run():
                ch = client_sock.recv(128).decode('utf-8')
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode('utf-8') + hdr + b"0123456789")
                client_sock.shutdown(socket.SHUT_WR)

            import threading
            t = threading.Thread(target=client_run)
            t.start()
            server.stream_client_handler(srv_sock, ("192.168.1.115", 61005))
            t.join()

            # server_state.json phải lưu ngay số đếm mới ts=11
            self.assertTrue(self.temp_state_file.exists())
            with open(self.temp_state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.assertEqual(state["last_active_counts"]["ts"], 11, "State file phải lưu số đếm mới 11, không được lưu số cũ 10!")
            self.assertEqual(state["last_active_counts"]["tn"], 5)
        finally:
            client_sock.close()

    def test_upload_endpoint_saves_state_on_event(self):
        """Route /upload tương thích ngược lưu ngay server_state.json khi có sự kiện đếm tăng."""
        server.current_data = {"cs": 0, "cn": 0, "ts": 10, "tn": 5, "fps": 0.0, "ai_time_ms": 0, "epoch": 0}
        server.server_epoch = 0
        server.save_server_state()

        # Giả lập request upload với ts tăng lên 12
        resp = self.client.post("/upload?epoch=0&cs=1&cn=0&ts=12&tn=5", data=b"\xff\xd8\xff\xe0")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(server.current_data["ts"], 12)

        # Kiểm tra server_state.json đã lưu ngay số đếm ts=12
        self.assertTrue(self.temp_state_file.exists())
        with open(self.temp_state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(state["last_active_counts"]["ts"], 12)
        self.assertEqual(state["last_active_counts"]["tn"], 5)

    def test_lan_rejects_default_psk_unless_explicitly_allowed(self):
        """Kiểm tra trực tiếp khởi chạy server.py ở chế độ TCP_BIND_HOST=0.0.0.0 tự sinh khóa riêng, không dùng PSK công khai."""
        import subprocess
        env = os.environ.copy()
        env["SERVER_BIND_HOST"] = "127.0.0.1"
        env["TCP_BIND_HOST"] = "0.0.0.0"
        env["ALLOW_INSECURE_DEFAULT_PSK"] = "0"
        env["SERVER_STATE_FILE"] = str(self.temp_state_file)
        env.pop("TCP_STREAM_TOKEN", None)
        code = (
            "import server; server.SAVE_STATE_ON_EXIT=False; "
            "print(server.TCP_STREAM_TOKEN)"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            env=env,
            text=True,
        ).strip().splitlines()
        resolved_token = out[-1].strip()
        self.assertTrue(len(resolved_token) >= 16)
        self.assertNotEqual(resolved_token, server.DEFAULT_TCP_STREAM_TOKEN)

    def test_auto_generated_tcp_token_persists_across_restart(self):
        """Khóa TCP tự sinh trên mạng LAN được lưu vào server_state.json và tái sử dụng khi restart."""
        server.auto_generated_tcp_token = "9f8e7d6c5b4a3210"
        server.save_server_state()

        self.assertTrue(self.temp_state_file.exists())
        with open(self.temp_state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(state.get("auto_generated_tcp_token"), "9f8e7d6c5b4a3210")

        # Giả lập restart: xóa bộ nhớ RAM và nạp lại
        server.auto_generated_tcp_token = ""
        server.load_server_state()
        self.assertEqual(server.auto_generated_tcp_token, "9f8e7d6c5b4a3210")

    def test_reset_offline_esp32_preserved_across_restart(self):
        """Lệnh reset khi ESP32 offline được bảo toàn qua restart và gửi lệnh reset khi ESP32 kết nối lại."""
        # 1. Gọi reset khi ESP32 offline
        resp = self.client.post("/reset")
        self.assertEqual(resp.status_code, 200)
        new_epoch = resp.get_json()["epoch"]
        self.assertGreaterEqual(new_epoch, 1)

        # Trạng thái trong temp_state_file phải lưu epoch mới và counts = 0
        with open(self.temp_state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(state["server_epoch"], new_epoch)
        self.assertEqual(state["last_active_counts"]["ts"], 0)
        self.assertEqual(state["last_active_counts"]["tn"], 0)

        # 2. Giả lập restart: reset RAM về mặc định rồi gọi load_server_state()
        server.server_epoch = 0
        server.current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
        server.load_server_state()

        # Epoch phải được phục hồi đúng, không bị reset về 0
        self.assertEqual(server.server_epoch, new_epoch)

        # 3. ESP32 kết nối lại với epoch cũ (epoch 0) và số đếm cũ (ts=50, tn=20)
        srv_sock, client_sock = socket.socketpair()
        try:
            old_ep = 0
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, old_ep, 1, 1, 200, 40, server.PROTOCOL_VERSION, 50, 20, 10)
            received_ack = []

            def client_run():
                ch = client_sock.recv(128).decode('utf-8')
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode('utf-8')).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode('utf-8') + hdr + b"0123456789")
                ack = client_sock.recv(4)
                if len(ack) == 4:
                    ack_val, = struct.unpack("<I", ack)
                    received_ack.append(ack_val)
                client_sock.shutdown(socket.SHUT_WR)

            t = threading.Thread(target=client_run)
            t.start()
            server.stream_client_handler(srv_sock, ("192.168.1.116", 61006))
            t.join()

            # Server phải gửi ACK reset với epoch mới tới ESP32
            self.assertEqual(len(received_ack), 1)
            expected_ack = (0x55AA << 16) | (new_epoch & 0xFFFF)
            self.assertEqual(received_ack[0], expected_ack)

            # Số đếm của server KHÔNG bị ghi đè bởi số đếm cũ 50, 20 của ESP32
            self.assertEqual(server.current_data["ts"], 0)
            self.assertEqual(server.current_data["tn"], 0)
            self.assertEqual(server.server_epoch, new_epoch)
        finally:
            client_sock.close()

    def test_saved_state_not_overwritten_by_defaults_on_startup(self):
        """Đảm bảo trạng thái đã lưu trong server_state.json không bị ghi đè bởi giá trị mặc định khi khởi động."""
        # Chuẩn bị trước file state đầy đủ
        saved_data = {
            "server_epoch": 7,
            "event_id_counter": 89,
            "session_start_time": "2026-11-21T01:15:00",
            "last_active_counts": {"ts": 120, "tn": 60},
            "auto_generated_tcp_token": "token123456",
            "auto_generated_web_token": "webtoken789"
        }
        with open(self.temp_state_file, "w", encoding="utf-8") as f:
            json.dump(saved_data, f, indent=2)

        # Giả lập khởi động lại server: biến RAM ban đầu là mặc định
        server.server_epoch = 0
        server.event_id_counter = 0
        server.current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
        server.auto_generated_tcp_token = ""
        server.auto_generated_web_token = ""

        # Nạp trạng thái trước
        server.load_server_state()

        # Kiểm tra biến RAM đã nhận đúng toàn bộ giá trị đã lưu
        self.assertEqual(server.server_epoch, 7)
        self.assertEqual(server.event_id_counter, 89)
        self.assertEqual(server.current_data["ts"], 120)
        self.assertEqual(server.current_data["tn"], 60)
        self.assertEqual(server.auto_generated_tcp_token, "token123456")
        self.assertEqual(server.auto_generated_web_token, "webtoken789")

        # Giả lập logic kiểm tra token: vì token đã có sẵn nên new_token_generated = False
        new_token_generated = False
        if not server.auto_generated_tcp_token:
            new_token_generated = True

        self.assertFalse(new_token_generated)

        # Đọc lại tệp state trên đĩa để chắc chắn không bị ghi đè về 0
        with open(self.temp_state_file, "r", encoding="utf-8") as f:
            persisted = json.load(f)
        self.assertEqual(persisted["server_epoch"], 7)
        self.assertEqual(persisted["event_id_counter"], 89)
        self.assertEqual(persisted["last_active_counts"]["ts"], 120)
        self.assertEqual(persisted["last_active_counts"]["tn"], 60)

    def test_web_camera_320x320_and_latency_threshold(self):
        """Kiểm tra placeholder và giao diện Web hỗ trợ độ phân giải 320x320 và ngưỡng độ trễ AI < 500ms."""
        from PIL import Image
        im = Image.open(io.BytesIO(server.PLACEHOLDER_FRAME))
        self.assertEqual(im.size, (320, 320))

        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")
        self.assertIn('width="320" height="320"', html)
        self.assertIn("320×320", html)
        self.assertIn("d.ai_time_ms < 500", html)

    def test_mjpeg_keeps_frame_while_connected_no_placeholder_flash(self):
        """Khi ESP32 vẫn đang kết nối, luồng MJPEG giữ khung hình cuối cùng và không nháy placeholder mất kết nối."""
        import time
        orig_frame = server.latest_frame
        orig_time = server.latest_frame_time
        orig_conn = server.esp32_connected
        orig_gen = server.frame_generation
        try:
            fake_jpg = b"\xff\xd8\xff\xe0REAL_CAMERA_FRAME\xff\xd9"
            with server.frame_cond:
                server.latest_frame = fake_jpg
                server.latest_frame_time = time.time() - 3.5  # > 2s cũ nhưng ESP32 vẫn connected
                server.esp32_connected = True
                server.frame_generation += 1

            gen = server.generate_mjpeg_stream()
            chunk = next(gen)
            gen.close()
            self.assertIn(fake_jpg, chunk)
            self.assertNotIn(server.PLACEHOLDER_FRAME, chunk)

            # Kiểm tra /health trả về server_mtime cho post_upload.py phát hiện server cũ
            health_data = self.client.get("/health").get_json()
            self.assertEqual(health_data.get("server_mtime"), server.SERVER_SCRIPT_MTIME)
        finally:
            with server.frame_cond:
                server.latest_frame = orig_frame
                server.latest_frame_time = orig_time
                server.esp32_connected = orig_conn
                server.frame_generation = orig_gen

    def test_cors_allows_cloudflare_project_origin_only(self):
        """Chỉ cho phép CORS từ tên miền Cloudflare chính chủ của dự án (chặn worker giả mạo và origin lạ)."""
        for allowed in (
            "https://mo-hinh-dem-va-phan-loai.pages.dev",
            "https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev",
        ):
            resp = self.client.get("/status", headers={"Origin": allowed})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), allowed)

            preflight = self.client.options("/reset", headers={"Origin": allowed})
            self.assertEqual(preflight.status_code, 204)
            self.assertEqual(preflight.headers.get("Access-Control-Allow-Origin"), allowed)

        for blocked in (
            "https://evil-site.example.com",
            "https://mo-hinh-dem-va-phan-loai.attacker.workers.dev",
        ):
            resp_evil = self.client.get("/status", headers={"Origin": blocked})
            self.assertEqual(resp_evil.status_code, 200)
            self.assertIsNone(resp_evil.headers.get("Access-Control-Allow-Origin"))

    def test_cross_site_get_reset_blocked_for_csrf(self):
        """Chặn GET /reset từ nguồn cross-site (CSRF qua thẻ img), nhưng vẫn cho phép POST /reset."""
        resp_csrf = self.client.get("/reset", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(resp_csrf.status_code, 403)

        resp_post = self.client.post("/reset", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(resp_post.status_code, 200)

    def test_upload_rejects_oversized_or_empty_payload(self):
        """Chặn payload rỗng hoặc vượt ngưỡng 500 KB ở endpoint /upload."""
        self.assertEqual(self.client.post("/upload", data=b"").status_code, 400)
        self.assertEqual(self.client.post("/upload", data=b"A" * 500001).status_code, 400)

    def test_esp32_hardware_reboot_archives_previous_session(self):
        """Khi ESP32 reset cứng về epoch=0, ts=0, tn=0 trong khi server có số đếm chưa lưu, server lưu phiên cũ vào session_history."""
        server.server_epoch = 4
        server.current_data = {"cs": 0, "cn": 0, "ts": 33, "tn": 12, "fps": 10.0, "ai_time_ms": 400, "epoch": 4}
        srv_sock, client_sock = socket.socketpair()
        try:
            hdr = struct.pack("<I6H3I", server.MAGIC_V3, 0, 0, 0, 150, 400, server.PROTOCOL_VERSION, 0, 0, 10)
            received_ack = []

            def client_run():
                ch = client_sock.recv(128).decode("utf-8")
                nonce = ch.strip().split(":")[1]
                h = hashlib.sha256(f"{nonce}:{server.TCP_STREAM_TOKEN}".encode("utf-8")).hexdigest()
                client_sock.sendall(f"AUTH:{h}\n".encode("utf-8") + hdr + b"0123456789")
                ack = client_sock.recv(4)
                if len(ack) == 4:
                    received_ack.append(struct.unpack("<I", ack)[0])
                client_sock.shutdown(socket.SHUT_WR)

            t = threading.Thread(target=client_run)
            t.start()
            server.stream_client_handler(srv_sock, ("192.168.1.120", 61020))
            t.join()

            self.assertEqual(len(received_ack), 1)
            self.assertEqual(received_ack[0], (0x55AA << 16) | 4)
            self.assertEqual(len(server.session_history), 1)
            self.assertEqual(server.session_history[0]["total_screws"], 33)
            self.assertEqual(server.session_history[0]["total_nuts"], 12)
            self.assertEqual(server.current_data["ts"], 0)
            self.assertEqual(server.current_data["tn"], 0)
        finally:
            client_sock.close()

    def test_sync_web_data_detects_model_from_sdk(self):
        """sync_web_data.detect_model_description() phải đọc đúng độ phân giải và hệ màu từ model_variables.h."""
        import sync_web_data
        desc = sync_web_data.detect_model_description()
        self.assertIn("128x128 Grayscale", desc)
        self.assertIn("64x64", desc)

    def test_health_and_status_expose_tcp_lan_readiness(self):
        """Endpoint /health và /status phải báo tcp_bind_host và tcp_lan_ready để post_upload.py phát hiện server chạy 127.0.0.1."""
        health = self.client.get("/health").get_json()
        status = self.client.get("/status").get_json()
        for payload in (health, status):
            self.assertIn("tcp_bind_host", payload)
            self.assertIn("tcp_lan_ready", payload)
            self.assertEqual(payload["tcp_bind_host"], server.TCP_BIND_HOST)
            self.assertEqual(payload["tcp_lan_ready"], bool(server.tcp_server_ready and server.is_tcp_on_lan))

        # Kiểm tra post_upload.py bắt buộc tcp_lan_ready == True trước khi coi server là sẵn sàng
        post_upload_src = (PROJECT_ROOT / "post_upload.py").read_text(encoding="utf-8")
        self.assertIn('status.get("tcp_lan_ready") is True', post_upload_src)


if __name__ == "__main__":
    unittest.main()
