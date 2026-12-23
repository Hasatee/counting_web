"""Khoi chay Cloudflare Tunnel va tu dong dong bo URL live len web Cloudflare Workers."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
LIVE_CONFIG_FILE = WEB_DIR / "data" / "live_config.json"
DEFAULT_LOCAL_ORIGIN = "http://127.0.0.1:5000"
PUBLIC_WEB_URL = "https://mo-hinh-dem-va-phan-loai.xuongsuper2004.workers.dev"
TRY_CF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DEFAULT_OPENER = urllib.request.build_opener()


def find_cloudflared() -> str:
    candidates = [
        r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
        r"C:\Program Files\cloudflared\cloudflared.exe",
        shutil.which("cloudflared") or "",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    raise FileNotFoundError(
        "Khong tim thay cloudflared.exe. Vui long cai Cloudflare Tunnel (winget install Cloudflare.cloudflared)."
    )


def find_cf_cli() -> str | None:
    appdata = os.environ.get("APPDATA", "")
    candidates = [
        str(Path(appdata) / "npm" / "cf.cmd") if appdata else "",
        shutil.which("cf.cmd") or "",
        shutil.which("cf") or "",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    return None


def http_get_json(url: str, timeout: float = 4.0) -> dict | None:
    parsed = urllib.parse.urlparse(url)
    is_local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
    openers = [DIRECT_OPENER] if is_local else [DIRECT_OPENER, DEFAULT_OPENER]

    for opener in openers:
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "Cache-Control": "no-cache", "User-Agent": "esp32-live-sync/1.0"},
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
    return None


def wait_for_tunnel_ready(tunnel_url: str, max_wait_s: float = 75.0) -> dict | None:
    # Quick Tunnel (*.trycloudflare.com) can vai giay de ban ghi DNS lan truyen;
    # cho 7s truoc luot truy van dau de tranh OS/ISP DNS luu cache NXDOMAIN (SOA TTL=60s).
    if ".trycloudflare.com" in tunnel_url.lower():
        print("[Cloudflare Live] Cho 7s de DNS Quick Tunnel lan truyen truoc khi kiem tra /health...", flush=True)
        time.sleep(7.0)
    deadline = time.time() + max_wait_s
    health_url = tunnel_url.rstrip("/") + "/health"
    while time.time() < deadline:
        data = http_get_json(health_url, timeout=4.0)
        if data and data.get("service") == "esp32-screw-counter":
            return data
        time.sleep(3.0)
    return None


def write_live_config(backend_url: str, mode: str) -> None:
    LIVE_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend_url": backend_url.rstrip("/"),
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
    }
    LIVE_CONFIG_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sync_and_deploy_web(tunnel_url: str, skip_deploy: bool = False) -> bool:
    write_live_config(tunnel_url, mode="cloudflare-tunnel")
    print(f"[Cloudflare Live] Da ghi URL Tunnel vao {LIVE_CONFIG_FILE.relative_to(ROOT)}", flush=True)

    # Dong bo du lieu dem moi nhat (summary/events/sessions)
    try:
        subprocess.run([sys.executable, str(ROOT / "sync_web_data.py")], cwd=str(ROOT), check=False)
    except Exception as exc:
        print(f"[Cloudflare Live] Canh bao sync_web_data.py: {exc}", flush=True)

    if skip_deploy:
        return True

    cf_bin = find_cf_cli()
    if not cf_bin:
        print("[Cloudflare Live] Khong tim thay cf CLI de tu dong deploy ./web.", flush=True)
        return False

    env = os.environ.copy()
    node_dir = r"C:\Program Files\nodejs"
    npm_dir = str(Path(env.get("APPDATA", "")) / "npm")
    env["PATH"] = f"{node_dir};{npm_dir};{env.get('PATH', '')}"

    print("[Cloudflare Live] Dang cap nhat web Cloudflare Workers voi URL camera moi...", flush=True)
    res = subprocess.run([cf_bin, "deploy", "./web"], cwd=str(ROOT), env=env)
    if res.returncode == 0:
        print(f"[Cloudflare Live] THANH CONG! Mo trang web: {PUBLIC_WEB_URL}", flush=True)
        return True
    print(
        f"[Cloudflare Live] Canh bao: cf deploy that bai (ma {res.returncode}). "
        f"Ban van co the mo truc tiep: {PUBLIC_WEB_URL}/?backend={tunnel_url}",
        flush=True,
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Khoi chay Cloudflare Tunnel cho Camera ESP32-S3")
    parser.add_argument("--origin", default=DEFAULT_LOCAL_ORIGIN, help="Dia chi server Flask cuc bo")
    parser.add_argument("--no-deploy", action="store_true", help="Khong tu dong chay cf deploy ./web")
    parser.add_argument("--force-deploy", action="store_true", help="Van deploy ./web ngay ca khi /health qua tunnel chua phan hoi")
    parser.add_argument("--protocol", default="", help="Giao thuc cloudflared (vd: http2, quic)")
    parser.add_argument("--status-file", default="", help="Tep JSON ghi trang thai tunnel de cong cu ngoai doc")
    args = parser.parse_args()

    print("=" * 74, flush=True)
    print(" CLOUDFLARE TUNNEL - KET NOI TRUC TIEP CAMERA ESP32-S3 LEN WEB CLOUDFLARE", flush=True)
    print(f" Origin cuc bo : {args.origin}", flush=True)
    print(f" Web Cloudflare: {PUBLIC_WEB_URL}", flush=True)
    print("=" * 74, flush=True)

    health_url = args.origin.rstrip("/") + "/health"
    local_health = http_get_json(health_url, timeout=3.0)
    if local_health:
        connected = local_health.get("connected", False)
        fps = local_health.get("fps", 0)
        auth_req = local_health.get("auth_required", False)
        tcp_lan_ready = local_health.get("tcp_lan_ready", True)
        tcp_bind_host = local_health.get("tcp_bind_host", "?")
        print(
            f"[Local Server] OK! ESP32-S3 connected={connected}, FPS={fps}, TCP={tcp_bind_host}:{local_health.get('tcp_port')}, Auth={auth_req}",
            flush=True,
        )
        if tcp_lan_ready is False:
            print(
                "[CANH BAO KET NOI] server.py dang chi mo cong TCP 5001 tren 127.0.0.1 (noi bo)!\n"
                "                   ESP32-S3 qua Wi-Fi/Hotspot se KHONG THE ket noi. Hay dong server cu va chay run_server.bat!",
                flush=True,
            )
        if not auth_req:
            print(
                "[CANH BAO BAO MAT] server.py hien KHONG bat SERVER_AUTH_TOKEN!\n"
                "                   Khi mo Cloudflare Tunnel cong khai, ai biet URL co the goi /reset, /clear_history, /upload.\n"
                "                   Khuyen nghi dat SERVER_AUTH_TOKEN truoc khi chia se cong khai.",
                flush=True,
            )
    else:
        print(
            f"[Canh bao] Chua thay server.py phan hoi tai {health_url}.\n"
            "           Hay chay run_server.bat de ESP32-S3 truyen camera vao server!",
            flush=True,
        )

    cf_bin = find_cloudflared()
    tunnel_name = os.environ.get("CLOUDFLARE_TUNNEL_NAME", "").strip()
    public_url_env = os.environ.get("CLOUDFLARE_PUBLIC_URL", "").strip()
    protocol = (args.protocol or os.environ.get("CLOUDFLARE_PROTOCOL", "")).strip()

    extra_flags = ["--no-autoupdate"]
    if protocol:
        extra_flags += ["--protocol", protocol]

    if tunnel_name:
        cmd = [cf_bin, "tunnel", *extra_flags, "run", tunnel_name]
        print(f"[Cloudflare] Khoi chay Named Tunnel: {tunnel_name}", flush=True)
    else:
        cmd = [cf_bin, "tunnel", *extra_flags, "--url", args.origin]
        print("[Cloudflare] Dang mo Quick Tunnel (https://*.trycloudflare.com)...", flush=True)

    detected_url = public_url_env if (tunnel_name and public_url_env) else ""
    publish_started = False
    registered_evt = threading.Event()
    stop_requested = False
    active_proc: subprocess.Popen | None = None

    def _handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[Cloudflare Live] Dang dung Cloudflare Tunnel...", flush=True)
        if active_proc and active_proc.poll() is None:
            try:
                active_proc.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    def _publish_worker(url: str, cf_pid: int) -> None:
        print(f"\n[Cloudflare Live] Da nhan URL Tunnel: {url}", flush=True)
        print("[Cloudflare Live] Dang cho cloudflared dang ky ket noi edge va xac minh /health...", flush=True)
        registered_evt.wait(timeout=20.0)
        remote_health = wait_for_tunnel_ready(url, max_wait_s=75.0)
        if remote_health:
            print(
                f"[Cloudflare Live] Tunnel hoat dong TOT! ESP32 connected={remote_health.get('connected')}, "
                f"FPS={remote_health.get('fps')}, AI={remote_health.get('ai_time_ms')}ms",
                flush=True,
            )
            deployed = sync_and_deploy_web(url, skip_deploy=args.no_deploy)
        elif args.force_deploy:
            print(
                "[Cloudflare Live] Canh bao: Chua kiem tra duoc /health qua tunnel trong 75s, "
                "tiep tuc dong bo vi co --force-deploy...",
                flush=True,
            )
            deployed = sync_and_deploy_web(url, skip_deploy=args.no_deploy)
        else:
            print(
                "[Cloudflare Live] CANH BAO: Khong xac minh duoc /health qua tunnel trong 75s -> "
                "KHONG tu dong deploy URL loi len Cloudflare (dung --force-deploy neu muon bo qua).",
                flush=True,
            )
            deployed = False
        status_payload = {
            "tunnel_url": url,
            "public_web_url": PUBLIC_WEB_URL,
            "direct_live_link": f"{PUBLIC_WEB_URL}/?backend={url}",
            "remote_health": remote_health,
            "deployed": deployed,
            "pid": cf_pid,
            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if args.status_file:
            Path(args.status_file).write_text(
                json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print("\n" + "=" * 74, flush=True)
        print(" KET NOI CAMERA ESP32-S3 VOI WEB CLOUDFLARE DA SAN SANG!", flush=True)
        print(f"   Web Cloudflare (tu dong ket noi): {PUBLIC_WEB_URL}", flush=True)
        print(f"   Link mo nhanh kem URL Tunnel    : {PUBLIC_WEB_URL}/?backend={url}", flush=True)
        print(f"   URL Tunnel truc tiep            : {url}", flush=True)
        print(" Giu cua so nay mo trong luc xem camera truc tiep. Nhan Ctrl+C de dung.", flush=True)
        print("=" * 74 + "\n", flush=True)

    def _trigger_publish(url: str, cf_pid: int) -> None:
        nonlocal publish_started
        if publish_started:
            return
        publish_started = True
        threading.Thread(target=_publish_worker, args=(url, cf_pid), daemon=True).start()

    max_attempts = 4
    last_rc = 0
    for attempt in range(1, max_attempts + 1):
        if stop_requested:
            break
        if attempt > 1:
            wait_s = 3 * attempt
            print(f"[Cloudflare] Thu mo lai Quick Tunnel (lan {attempt}/{max_attempts}) sau {wait_s}s...", flush=True)
            time.sleep(wait_s)
            detected_url = public_url_env if (tunnel_name and public_url_env) else ""
            publish_started = False
            registered_evt.clear()

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        active_proc = proc

        if detected_url:
            _trigger_publish(detected_url, proc.pid)

        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "Registered tunnel connection" in line:
                    registered_evt.set()
                if not detected_url:
                    m = TRY_CF_RE.search(line)
                    if m:
                        detected_url = m.group(0)
                        _trigger_publish(detected_url, proc.pid)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        last_rc = proc.returncode or 0
        if detected_url or stop_requested:
            break
    return last_rc


if __name__ == "__main__":
    raise SystemExit(main())
