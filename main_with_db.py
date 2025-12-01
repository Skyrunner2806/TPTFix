import cv2
import json
import time
import numpy as np
import pickle
from skimage.transform import resize

# === IMPORT UNTUK DATABASE ===
import psycopg2
from datetime import datetime

# ======================================================================
# KONFIGURASI PENTING
# ======================================================================

RTSP_URL = "rtsp://admin:TPT2025!@167.205.48.183/"

SLOTS_JSON_PATH = r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\slots_cctv2.json"
MODEL_PATH      = r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\model.p"

SHOW           = True
INPUT_SIZE     = 15
FRAME_STEP     = 30
DECISION_THR   = 0.80
ASSUMED_FPS    = 30.0

MAX_WIDTH  = 1920
MAX_HEIGHT = 1080

# === KONFIGURASI DATABASE POSTGRESQL ===
DB_CONFIG = {
    "host": "localhost",
    "dbname": "postgres",
    "user": "postgres",
    "password": "123fikar",
    "port": 5432,
}
DB_TABLE_NAME = "parking_occupancy"

# ======================================================================
# FUNGSI UTILITAS
# ======================================================================

def load_slots(json_path, video_shape_hw):
    H, W = video_shape_hw
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"ERROR: File slots.json tidak ditemukan di {json_path}")
    except json.JSONDecodeError:
        raise SystemExit(f"ERROR: Gagal membaca format JSON di {json_path}")

    slots_raw = data.get("slots", [])
    meta_sz = data.get("meta", {}).get("image_size", [H, W])  # [H, W]
    H0, W0 = int(meta_sz[0]), int(meta_sz[1])
    sx, sy = W / max(1, W0), H / max(1, H0)

    slots = []
    for s in slots_raw:
        pts0 = np.array(s["points"], dtype=np.float32)
        pts = np.stack([pts0[:, 0] * sx, pts0[:, 1] * sy], axis=1).astype(np.int32)
        sid = int(s.get("id", len(slots) + 1))
        
        cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
        x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
        x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
        
        slots.append({
            "id": sid,
            "points": pts,
            "center": (cx, cy),
            "bbox": (int(x_min), int(y_min), int(x_max), int(y_max))
        })
    return slots

def crop_slot_patch(frame, slot, apply_mask=False):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = slot["bbox"]
    
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    patch = frame[y1:y2, x1:x2].copy()
    if patch.size == 0:
        return None

    if apply_mask:
        mask = np.zeros(patch.shape[:2], dtype=np.uint8)
        pts = slot["points"].copy()
        pts[:, 0] -= x1
        pts[:, 1] -= y1
        cv2.fillPoly(mask, [pts], 255)
        patch[mask == 0] = 0

    return patch

def patch_to_features(patch):
    patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    patch_resized = resize(patch_rgb, (INPUT_SIZE, INPUT_SIZE), anti_aliasing=True)
    return patch_resized.flatten()

def predict_occupied(clf, patch):
    if patch is None:
        return False

    feat = patch_to_features(patch)
    try:
        score = clf.decision_function([feat])[0]
        return score > DECISION_THR
    except Exception as e:
        print(f"[ERROR] Gagal melakukan prediksi: {e}")
        return False

# ======================================================================
# FUNGSI DATABASE
# ======================================================================

def init_db():
    """
    Membuka koneksi ke PostgreSQL dan memastikan tabel ada.
    Mengembalikan (conn, cur). Jika gagal, (None, None).
    """
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        # Buat tabel kalau belum ada (tanpa kolom frame)
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {DB_TABLE_NAME} (
                id SERIAL PRIMARY KEY,
                ts TIMESTAMPTZ NOT NULL,
                occupied INTEGER,
                empty INTEGER,
                total_slots INTEGER
            );
        """)
        conn.commit()
        print("[INFO] Terkoneksi ke database & tabel siap digunakan.")
        return conn, cur
    except Exception as e:
        print(f"[WARN] Gagal koneksi ke database, logging DB dimatikan: {e}")
        return None, None

def insert_occupancy(cur, conn, occupied, empty, total_slots):
    """
    Insert satu baris data occupancy ke database (tanpa kolom frame).
    """
    try:
        cur.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME} (ts, occupied, empty, total_slots)
            VALUES (%s, %s, %s, %s);
            """,
            (datetime.now(), occupied, empty, total_slots)
        )
        conn.commit()
    except Exception as e:
        print(f"[ERROR] Gagal insert ke database: {e}")

# ======================================================================
# FUNGSI UTAMA
# ======================================================================

def main():
    # === Inisialisasi Database ===
    conn, cur = init_db()

    # 1. Buka Stream Kamera
    print(f"[INFO] Mencoba membuka stream: {RTSP_URL}")
    cap = cv2.VideoCapture(RTSP_URL)
    
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Gagal membuka stream kamera dari URL {RTSP_URL}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("ERROR: Gagal membaca frame pertama dari stream.")
        
    H, W = frame.shape[:2]

    fps_cam = cap.get(cv2.CAP_PROP_FPS)
    if not fps_cam or fps_cam <= 0 or fps_cam > 1000:
        FPS = ASSUMED_FPS
        print(f"[WARN] FPS tidak valid ({fps_cam:.1f}). Menggunakan FPS Asumsi: {FPS:.1f}")
    else:
        FPS = fps_cam

    print(f"[INFO] Resolusi Frame: {W}x{H}, FPS (Aman): {FPS:.1f}")

    # 2. Load slot & model
    slots = load_slots(SLOTS_JSON_PATH, (H, W))
    if not slots:
        raise SystemExit("ERROR: slots.json kosong—pastikan annotasi slot parkir sudah benar.")

    print(f"[INFO] Jumlah slot terdeteksi: {len(slots)}")
    print(f"[INFO] Memuat classifier dari: {MODEL_PATH}")
    try:
        with open(MODEL_PATH, "rb") as f:
            clf = pickle.load(f)
    except FileNotFoundError:
        raise SystemExit(f"ERROR: File model.p tidak ditemukan di {MODEL_PATH}")
    except Exception as e:
        if "InconsistentVersionWarning" in str(e):
            print("[WARN] Versi Scikit-learn tidak konsisten. Prediksi mungkin terpengaruh.")
        raise SystemExit(f"ERROR: Gagal memuat model.p: {e}")

    if SHOW:
        cv2.namedWindow("CCTV Hikvision", cv2.WINDOW_NORMAL)

    last_slot_taken = [False] * len(slots)
    last_occupied_count = 0
    
    frame_idx = 0
    t0 = time.time()
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Gagal membaca frame dari stream, mengakhiri proses.")
                break
            frame_idx += 1

            # Hanya klasifikasi tiap FRAME_STEP frame
            if frame_idx % FRAME_STEP == 0:
                current_slot_taken = []
                for s in slots:
                    patch = crop_slot_patch(frame, s, apply_mask=False)
                    occupied = predict_occupied(clf, patch)
                    current_slot_taken.append(occupied)

                last_slot_taken = current_slot_taken
                last_occupied_count = int(sum(current_slot_taken))
                total_slots = len(slots)
                empty_count = total_slots - last_occupied_count

                # Insert ke database (tanpa frame)
                if conn is not None and cur is not None:
                    insert_occupancy(
                        cur, conn,
                        occupied=last_occupied_count,
                        empty=empty_count,
                        total_slots=total_slots
                    )
            
            # Visualisasi
            vis = frame.copy()

            for i, s in enumerate(slots):
                color = (0, 0, 255) if last_slot_taken[i] else (0, 200, 0)
                cv2.polylines(vis, [s["points"]], True, color, 2)
                cx, cy = s["center"]
                cv2.putText(vis, str(s["id"]), (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.rectangle(vis, (10, 10), (380, 90), (0, 0, 0), -1)
            cv2.putText(vis,
                        "Status Parkir:", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(vis,
                        f"Terisi: {last_occupied_count}/{len(slots)}",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if SHOW:
                h_disp, w_disp = vis.shape[:2]
                scale = min(MAX_WIDTH / w_disp, MAX_HEIGHT / h_disp)
                new_w = int(w_disp * scale)
                new_h = int(h_disp * scale)
                vis_resized = cv2.resize(vis, (new_w, new_h))

                cv2.imshow("CCTV Hikvision", vis_resized)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        if conn is not None:
            try:
                if cur is not None:
                    cur.close()
                conn.close()
            except:
                pass

        print(f"\n[DONE] {frame_idx} frames diproses dalam {time.time()-t0:.1f} detik.")

if __name__ == "__main__":
    main()
