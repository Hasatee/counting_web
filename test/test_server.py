import io
import os
import sys
import json
import struct
import socket
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import server


class TestServerEndpoints(unittest.TestCase):
    def setUp(self):
        server.app.testing = True
        self.client = server.app.test_client()
        self.orig_auth_token = server.SERVER_AUTH_TOKEN
        self.orig_tcp_token = server.TCP_STREAM_TOKEN
        server.SERVER_AUTH_TOKEN = ""  # Default unauthenticated for generic route tests
        server.TCP_STREAM_TOKEN = ""

        # Chuyển hướng SESSION_FILE và EVENTS_FILE sang file tạm riêng để không bao giờ ghi đè lịch sử thật
        self.temp_session_file = Path(__file__).resolve().parent / "temp_test_session_history.json"
        self.orig_session_file = server.SESSION_FILE
        server.SESSION_FILE = self.temp_session_file

        self.temp_events_file = Path(__file__).resolve().parent / "temp_test_detection_events.jsonl"
        self.orig_events_file = server.EVENTS_FILE
        server.EVENTS_FILE = self.temp_events_file

        # Đánh dấu tcp_server_ready = True cho test client Flask
        self.orig_tcp_ready = server.tcp_server_ready
        server.tcp_server_ready = True

        # Sao lưu trạng thái RAM
        with server.data_lock:
            self.orig_session_history = list(server.session_history)
            self.orig_realtime_events = list(server.realtime_events)
            self.orig_current_data = dict(server.current_data)
            self.orig_session_counter = server.session_id_counter
            self.orig_event_counter = server.event_id_counter
            self.orig_epoch = server.server_epoch

            server.realtime_events.clear()
            server.session_history.clear()
            server.current_data = {"cs": 0, "cn": 0, "ts": 0, "tn": 0, "fps": 0.0, "ai_time_ms": 0}
            server.event_id_counter = 0
            server.session_id_counter = 0
            server.server_epoch = 0

    def tearDown(self):
        server.SERVER_AUTH_TOKEN = self.orig_auth_token
        server.TCP_STREAM_TOKEN = self.orig_tcp_token
        server.tcp_server_ready = self.orig_tcp_ready

        # Dọn dẹp file tạm và khôi phục SESSION_FILE & EVENTS_FILE gốc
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

    def test_clear_history(self):
        # Create an event and a session
        with server.frame_cond:
            server.current_data["ts"] = 5
            server.check_and_record_event(5, 0)
        self.client.get("/reset")

        # Verify not empty
        status_data = self.client.get("/status").get_json()
        self.assertTrue(len(status_data["session_history"]) > 0)

        # Clear
        resp = self.client.post("/clear_history")
        self.assertEqual(resp.status_code, 200)

        status_data = self.client.get("/status").get_json()
        self.assertEqual(len(status_data["session_history"]), 0)
        self.assertEqual(len(status_data["realtime_events"]), 0)
        self.assertEqual(status_data["latest_session_id"], 0)
        self.assertEqual(status_data["latest_event_id"], 0)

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
        """Kết nối với magic v2 cũ (0xAA55AA55) bị từ chối rõ ràng."""
        srv_sock, client_sock = socket.socketpair()
        try:
            # Gửi header 28 bytes nhưng magic cũ 0xAA55AA55
            legacy_hdr = struct.pack("<I6H3I", server.MAGIC_V2, 1, 0, 0, 200, 40, 2, 0, 0, 100)
            client_sock.sendall(legacy_hdr + b"X" * 100)

            server.stream_client_handler(srv_sock, ("192.168.1.101", 55555))
            # Kết nối phải bị đóng và không được gán thành active_stream_conn
            with server.active_stream_lock:
                self.assertNotEqual(server.active_stream_conn, srv_sock)
        finally:
            client_sock.close()

    def test_tcp_device_auth_required_when_configured(self):
        """Khi TCP_STREAM_TOKEN được thiết lập, kết nối thiếu token hoặc sai token bị từ chối ngay lập tức."""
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

            # 2. Thử gửi AUTH với sai token
            srv2, cli2 = socket.socketpair()
            cli2.sendall(b"AUTH:wrong_token_here\n" + hdr + b"0123456789")
            server.stream_client_handler(srv2, ("192.168.1.106", 50002))
            cli2.close()

            with server.active_stream_lock:
                self.assertEqual(server.active_stream_conn, dummy_conn)

            # 3. Gửi AUTH với đúng token -> xác thực thành công
            srv3, cli3 = socket.socketpair()
            cli3.sendall(b"AUTH:device_secret_token_xyz\n" + hdr + b"0123456789")
            # cli3 đóng sau khi gửi 1 frame để handler kết thúc vòng lặp sau khi nhận frame 1
            cli3.shutdown(socket.SHUT_WR)
            server.stream_client_handler(srv3, ("192.168.1.107", 50003))
            cli3.close()

            # Handler đã chấp nhận và xử lý kết nối này (đã qua bước handover)
            self.assertEqual(server.current_data["ts"], 10)
            self.assertEqual(server.current_data["tn"], 5)
        finally:
            with server.active_stream_lock:
                server.active_stream_conn = None
            dummy_conn.close()

    def test_cpp_stream_packet_header_binary_layout(self):
        """Kiểm tra chính xác layout nhị phân của StreamPacketHeader khớp 100% với struct C++ trên ESP32."""
        # Struct C++ trong main.cpp:
        # struct __attribute__((packed)) StreamPacketHeader {
        #     uint32_t magic;      // 0..3 (4B)
        #     uint16_t epoch;      // 4..5 (2B)
        #     uint16_t cs;         // 6..7 (2B)
        #     uint16_t cn;         // 8..9 (2B)
        #     uint16_t fps;        // 10..11 (2B)
        #     uint16_t ai_time_ms; // 12..13 (2B)
        #     uint16_t version;    // 14..15 (2B)
        #     uint32_t ts;         // 16..19 (4B)
        #     uint32_t tn;         // 20..23 (4B)
        #     uint32_t jpg_len;    // 24..27 (4B)
        # }; // Total: 28 bytes
        fmt = "<I6H3I"
        self.assertEqual(struct.calcsize(fmt), 28)
        self.assertEqual(struct.calcsize("<I"), 4)       # magic @ offset 0
        self.assertEqual(struct.calcsize("<IH"), 6)      # epoch @ offset 4
        self.assertEqual(struct.calcsize("<I2H"), 8)     # cs @ offset 6
        self.assertEqual(struct.calcsize("<I3H"), 10)    # cn @ offset 8
        self.assertEqual(struct.calcsize("<I4H"), 12)    # fps @ offset 10
        self.assertEqual(struct.calcsize("<I5H"), 14)    # ai_time_ms @ offset 12
        self.assertEqual(struct.calcsize("<I6H"), 16)    # version @ offset 14
        self.assertEqual(struct.calcsize("<I6HI"), 20)   # ts @ offset 16
        self.assertEqual(struct.calcsize("<I6H2I"), 24)  # tn @ offset 20
        self.assertEqual(struct.calcsize("<I6H3I"), 28)  # jpg_len @ offset 24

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


if __name__ == "__main__":
    unittest.main()
