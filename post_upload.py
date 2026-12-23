import os
import json
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

Import("env")
if hasattr(env, "IsIntegrationDump") and env.IsIntegrationDump():
    Return()

PROJECT_DIR = Path(env.subst("$PROJECT_DIR"))
SERVER_FILE = PROJECT_DIR / "server.py"
LOG_FILE = PROJECT_DIR / ".pio" / "server.log"
WEB_URL = "http://127.0.0.1:5000/"
WEB_PORT = 5000
TCP_PORT = 5001
SERVICE_ID = "esp32-screw-counter"
REQUIRED_PROTOCOL = "tcp-stream-v3"
LOCAL_OPENER = build_opener(ProxyHandler({}))


def port_is_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def is_project_server_running():
    try:
        health_request = Request(WEB_URL + "health")
        with LOCAL_OPENER.open(health_request, timeout=0.8) as response:
            if response.status != 200:
                return False
            status = json.loads(response.read().decode("utf-8"))
        expected_mtime = int(SERVER_FILE.stat().st_mtime) if SERVER_FILE.exists() else None
        return (status.get("service") == SERVICE_ID and
                status.get("protocol") == REQUIRED_PROTOCOL and
                status.get("server_mtime") == expected_mtime and
                status.get("tcp_ready") is True and
                status.get("tcp_lan_ready") is True and
                status.get("tcp_bind_host") not in (None, "", "127.0.0.1", "localhost") and
                status.get("tcp_port") == TCP_PORT and
                port_is_open(TCP_PORT))
    except Exception:
        return False


def is_project_process(pid, health_is_our_service=False):
    """Xác minh PID có đúng là tiến trình Python chạy server.py của chính dự án này hay không."""
    try:
        ps_script = (
            f"Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' "
            "| Select-Object -Property Name, CommandLine | ConvertTo-Json -Compress"
        )
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore").strip()
        if not out:
            return False
        data = json.loads(out)
        if isinstance(data, list) and data:
            data = data[0]
        proc_name = (data.get("Name") or "").lower()
        cmd_line = (data.get("CommandLine") or "").lower().replace("/", "\\")

        # Chỉ dừng tiến trình nếu đúng là python và đường dẫn lệnh khớp với dự án hiện tại
        is_python = "python" in proc_name
        proj_server_path = str(SERVER_FILE).lower().replace("/", "\\")
        proj_dir_path = str(PROJECT_DIR).lower().replace("/", "\\")
        is_our_project = (
            proj_server_path in cmd_line
            or (proj_dir_path in cmd_line and "server.py" in cmd_line)
            or (health_is_our_service and "server.py" in cmd_line)
        )
        return is_python and is_our_project
    except Exception:
        return False


def is_health_our_service():
    try:
        with LOCAL_OPENER.open(Request(WEB_URL + "health"), timeout=0.8) as response:
            if response.status != 200:
                return False
            status = json.loads(response.read().decode("utf-8"))
        return status.get("service") == SERVICE_ID
    except Exception:
        return False


def kill_processes_on_ports(ports):
    if os.name != "nt":
        return
    health_ours = is_health_our_service()
    for port in ports:
        try:
            ps_script = (
                f"Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue "
                "| Select-Object -ExpandProperty OwningProcess -Unique"
            )
            pids = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="ignore").strip().split()
            for pid in pids:
                if pid and pid.isdigit() and int(pid) > 0 and int(pid) != os.getpid():
                    pid_int = int(pid)
                    if is_project_process(pid_int, health_is_our_service=health_ours):
                        print(f"[Post-Upload] Stopping old project server on port {port} (PID {pid_int})...")
                        subprocess.run(
                            ["taskkill", "/F", "/PID", str(pid_int)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    else:
                        print(f"[Post-Upload] CANH BAO: Cong {port} dang duoc su dung boi tien trinh khac (PID {pid_int}). Khong the tu dong dung tien trinh nay.")
        except Exception:
            pass


def open_dashboard():
    print(f"\n=======================================================")
    print(f"[Post-Upload] MO TRINH DUYET KET NOI CAMERA: {WEB_URL}")
    print(f"=======================================================\n")
    try:
        if os.name == "nt":
            os.system(f'start "" "{WEB_URL}"')
        else:
            webbrowser.open_new_tab(WEB_URL)
    except Exception as exc:
        print(f"[Post-Upload] Khong the tu dong mo trinh duyet: {exc}")
        print(f"[Post-Upload] Vui long truy cap thu cong: {WEB_URL}")


def after_upload(source, target, env):
    print("\n[Post-Upload] Nap code thanh cong! Dang kiem tra Web Server...")
    
    web_ready = port_is_open(WEB_PORT)
    tcp_ready = port_is_open(TCP_PORT)

    if web_ready and tcp_ready and is_project_server_running():
        print("[Post-Upload] Server dang hoat dong tot. Mo giao dien Web ngay...")
        open_dashboard()
        return

    # Nếu port bị chiếm bởi tiến trình cũ/lỗi hoặc server chỉ nghe nội bộ 127.0.0.1, giải phóng port và khởi động lại
    if web_ready or tcp_ready:
        print("[Post-Upload] Phat hien server cu hoac chi nghe 127.0.0.1 tren port 5000/5001, dang khoi dong lai che do LAN (0.0.0.0)...")
        kill_processes_on_ports([WEB_PORT, TCP_PORT])
        close_deadline = time.monotonic() + 3.0
        while time.monotonic() < close_deadline:
            if not port_is_open(WEB_PORT) and not port_is_open(TCP_PORT):
                break
            time.sleep(0.2)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    breakaway_flags = 0
    if os.name == "nt":
        CREATE_BREAKAWAY_FROM_JOB = 0x01000000
        flags = (subprocess.DETACHED_PROCESS |
                 subprocess.CREATE_NEW_PROCESS_GROUP |
                 subprocess.CREATE_NO_WINDOW)
        breakaway_flags = flags | CREATE_BREAKAWAY_FROM_JOB

    python_bin = "D:\\python\\python.exe" if Path("D:/python/python.exe").exists() else sys.executable
    print(f"[Post-Upload] Khoi dong Server: {python_bin} {SERVER_FILE.name}")

    server_env = os.environ.copy()
    if server_env.get("TCP_BIND_HOST", "").strip() in ("", "127.0.0.1", "localhost"):
        server_env["TCP_BIND_HOST"] = "0.0.0.0"
    server_env.setdefault("ALLOW_INSECURE_DEFAULT_PSK", "1")

    try:
        with LOG_FILE.open("ab") as log_file:
            popen_kwargs = dict(
                cwd=str(PROJECT_DIR),
                env=server_env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                close_fds=True,
            )
            try:
                process = subprocess.Popen(
                    [python_bin, "-u", str(SERVER_FILE)],
                    creationflags=breakaway_flags if os.name == "nt" else 0,
                    **popen_kwargs,
                )
            except OSError:
                process = subprocess.Popen(
                    [python_bin, "-u", str(SERVER_FILE)],
                    creationflags=flags,
                    **popen_kwargs,
                )
    except Exception as exc:
        print(f"[Post-Upload] Khong the khoi chay server: {exc}")
        open_dashboard()
        return

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if is_project_server_running():
            print("[Post-Upload] Server da san sang tren cong 5000 & 5001!")
            time.sleep(0.5)
            open_dashboard()
            return
        if process.poll() is not None:
            print(f"[Post-Upload] Server thoat voi ma {process.returncode}. Xem log: {LOG_FILE}")
            return
        time.sleep(0.4)

    print(f"[Post-Upload] Server chua phan hoi trong 15s. Mo trinh duyet truc tiep...")
    open_dashboard()


env.AddPostAction("upload", after_upload)
