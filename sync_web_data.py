"""Đồng bộ dữ liệu thống kê đếm (không chứa token/mật khẩu) sang web/data/ cho Cloudflare Pages / Workers."""
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB_DATA_DIR = ROOT / "web" / "data"
SESSION_FILE = ROOT / "session_history.json"
EVENTS_FILE = ROOT / "detection_events.jsonl"
STATE_FILE = ROOT / "server_state.json"


def load_sessions():
    if not SESSION_FILE.exists():
        return []
    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def load_events():
    if not EVENTS_FILE.exists():
        return []
    events = []
    with EVENTS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                if isinstance(ev, dict):
                    events.append({
                        "id": int(ev.get("id", 0)),
                        "time": str(ev.get("time", "")),
                        "delta_s": int(ev.get("delta_s", 0)),
                        "delta_n": int(ev.get("delta_n", 0)),
                        "total_s": int(ev.get("total_s", 0)),
                        "total_n": int(ev.get("total_n", 0)),
                        "total_all": int(ev.get("total_all", 0)),
                    })
            except Exception:
                continue
    # Sắp xếp mới nhất lên đầu
    events.sort(key=lambda e: e["id"], reverse=True)
    return events


def load_safe_counts():
    """Chỉ lấy số đếm ts/tn hiện tại (tuyệt đối không xuất token bảo mật)."""
    if not STATE_FILE.exists():
        return {"ts": 0, "tn": 0}
    try:
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        counts = st.get("last_active_counts") or {}
        return {
            "ts": int(counts.get("ts", 0)),
            "tn": int(counts.get("tn", 0)),
        }
    except Exception:
        return {"ts": 0, "tn": 0}


def main():
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions()
    events = load_events()
    active_counts = load_safe_counts()

    total_hist_s = sum(int(s.get("total_screws", 0)) for s in sessions)
    total_hist_n = sum(int(s.get("total_nuts", 0)) for s in sessions)

    summary = {
        "project": "Hệ Thống Phân Loại & Đếm Đối Tượng AI (ESP32-S3 FOMO)",
        "model": "Edge Impulse FOMO MobileNetV2 0.35 INT8 (256x256 -> lưới 64x64 + Peak NMS sub-pixel 256x256)",
        "camera_resolution": "320x320",
        "ai_latency_target_ms": 1000,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "active_counts": active_counts,
        "sessions_count": len(sessions),
        "events_count": len(events),
        "history_total_screws": total_hist_s,
        "history_total_nuts": total_hist_n,
        "history_total_items": total_hist_s + total_hist_n,
    }

    (WEB_DATA_DIR / "session_history.json").write_text(
        json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (WEB_DATA_DIR / "detection_events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (WEB_DATA_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Sync] Exported {len(sessions)} sessions & {len(events)} events to {WEB_DATA_DIR}")


if __name__ == "__main__":
    main()
