import cv2
import json
import time
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from skimage.transform import resize 

# ==============================================================================
# KONFIGURASI PENTING (HARAP SESUAIKAN JALUR FILE DAN PARAMETER)
# ==============================================================================

# ------------- Sumber Video (RTSP Camera) -------------
# Diganti supaya sama dengan kode CCTV yang sudah jalan
RTSP_URL = "rtsp://admin:TPT2025!@167.205.48.183/"

# ---------------- Jalur File (Paths) ----------------
SLOTS_JSON_PATH = r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\slots_cctv2.json"
MODEL_PATH      = r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\model.p"
OUT_DIR         = Path(r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\testing_classifier")
OUT_VIDEO_PATH  = OUT_DIR / "annotated_classifier_webcam.mp4"
OUT_CSV_PATH    = OUT_DIR / "occupancy_classifier_webcam.csv"

# -------------- Parameter Deteksi -----------------
SHOW           = True            # Tampilkan jendela video
INPUT_SIZE     = 15              # Ukuran patch yang digunakan saat training model (misalnya 15x15)
FRAME_STEP     = 30              # Proses tiap 30 frame
DECISION_THR   = 0.50            # Threshold untuk 'Occupied'
ASSUMED_FPS    = 30.0            # FPS asumsi jika tidak terbaca

# Batas maksimal ukuran window (seperti kode CCTV sederhana)
MAX_WIDTH  = 1920
MAX_HEIGHT = 1080

# ==============================================================================
# FUNGSI UTILITAS
# ==============================================================================

def ensure_outdir(p: Path):
    """Memastikan direktori output ada."""
    p.mkdir(parents=True, exist_ok=True)

def load_slots(json_path, video_shape_hw):
    """
    Memuat data poligon slot parkir dari file JSON.
    Melakukan autoscaling jika resolusi JSON berbeda dengan frame kamera.
    """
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
        # Poin poligon asli
        pts0 = np.array(s["points"], dtype=np.float32)
        
        # Scaling poin poligon ke resolusi frame saat ini
        pts = np.stack([pts0[:, 0] * sx, pts0[:, 1] * sy], axis=1).astype(np.int32)
        sid = int(s.get("id", len(slots) + 1))
        
        # Menghitung titik pusat dan bounding box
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
    """Memotong area slot parkir (patch) dari frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = slot["bbox"]
    
    # Memastikan batas bbox tidak keluar dari frame
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    patch = frame[y1:y2, x1:x2].copy()
    if patch.size == 0:
        return None

    if apply_mask:
        # Menerapkan mask untuk memotong bentuk poligon jika diperlukan
        mask = np.zeros(patch.shape[:2], dtype=np.uint8)
        pts = slot["points"].copy()
        pts[:, 0] -= x1
        pts[:, 1] -= y1
        cv2.fillPoly(mask, [pts], 255)
        patch[mask == 0] = 0

    return patch

def patch_to_features(patch):
    """Preprocessing patch gambar untuk input classifier."""
    # Konversi ke RGB (penting jika model dilatih pada RGB)
    patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    # Resize ke ukuran yang sesuai dengan input model
    patch_resized = resize(patch_rgb, (INPUT_SIZE, INPUT_SIZE), anti_aliasing=True)
    # Meratakan (flatten) gambar menjadi vektor fitur
    return patch_resized.flatten()

def predict_occupied(clf, patch):
    """Melakukan prediksi menggunakan classifier yang dimuat."""
    if patch is None:
        return False

    feat = patch_to_features(patch)
    # Menggunakan decision_function untuk mendapatkan skor
    try:
        score = clf.decision_function([feat])[0]
        # Jika skor > threshold, dianggap 'occupied'
        return score > DECISION_THR
    except Exception as e:
        print(f"[ERROR] Gagal melakukan prediksi: {e}")
        return False

# ==============================================================================
# FUNGSI UTAMA (MAIN)
# ==============================================================================

def main():
    # 1. Persiapan Direktori
    ensure_outdir(OUT_DIR)

    # 2. Buka Stream Kamera
    print(f"[INFO] Mencoba membuka stream: {RTSP_URL}")
    cap = cv2.VideoCapture(RTSP_URL)
    
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Gagal membuka stream kamera dari URL {RTSP_URL}")

    # Opsional: coba set resolusi (sering diabaikan oleh RTSP)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    
    # 3. Baca Frame Awal dan Dapatkan Metadata
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("ERROR: Gagal membaca frame pertama dari stream.")
        
    H, W = frame.shape[:2]

    # 4. Baca FPS dari kamera (atau pakai asumsi)
    fps_cam = cap.get(cv2.CAP_PROP_FPS)
    if not fps_cam or fps_cam <= 0 or fps_cam > 1000:
        FPS = ASSUMED_FPS
        print(f"[WARN] FPS tidak valid ({fps_cam:.1f}). Menggunakan FPS Asumsi: {FPS:.1f}")
    else:
        FPS = fps_cam

    print(f"[INFO] Resolusi Frame: {W}x{H}, FPS (Aman): {FPS:.1f}")

    # 5. Siapkan Video Writer (menggunakan resolusi asli frame)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO_PATH), fourcc, FPS, (W, H))

    # 6. Muat Slot Parkir dan Classifier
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

    # 7. Setup Jendela Tampilan (sesuai kode CCTV)
    if SHOW:
        cv2.namedWindow("CCTV Hikvision", cv2.WINDOW_NORMAL)

    # 8. Inisialisasi Status Persisten
    last_slot_taken = [False] * len(slots)
    last_occupied_count = 0
    
    rows = []
    frame_idx = 0
    t0 = time.time()
    
    # 9. Main Loop Deteksi
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Gagal membaca frame dari stream, mengakhiri proses.")
            break
        frame_idx += 1

        # Gunakan frame resolusi asli untuk cropping & overlay
        # (tidak di-resize di sini, hanya nanti untuk display)

        # --- Frame Skipping: klasifikasi tiap FRAME_STEP frame ---
        if frame_idx % FRAME_STEP == 0:
            current_slot_taken = []
            for s in slots:
                patch = crop_slot_patch(frame, s, apply_mask=False)
                occupied = predict_occupied(clf, patch)
                current_slot_taken.append(occupied)

            # Update status
            last_slot_taken = current_slot_taken
            last_occupied_count = int(sum(current_slot_taken))

            # Simpan ke rows untuk CSV
            row = {
                "frame": frame_idx,
                "time_s": round(frame_idx / FPS, 3),
                "occupied": last_occupied_count,
                "total_slots": len(slots)
            }
            for i, s in enumerate(slots):
                row[f"slot_{s['id']}"] = int(last_slot_taken[i])  # 1 = occupied, 0 = empty
            rows.append(row)
        
        # --- Visualisasi Hasil ---
        vis = frame.copy()

        for i, s in enumerate(slots):
            color = (0, 0, 255) if last_slot_taken[i] else (0, 200, 0)
            cv2.polylines(vis, [s["points"]], True, color, 2)
            cx, cy = s["center"]
            cv2.putText(vis, str(s["id"]), (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Header status
        cv2.rectangle(vis, (10, 10), (380, 70), (0, 0, 0), -1)
        cv2.putText(vis,
                    "Status Parkir:", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis,
                    f"Terisi: {last_occupied_count}/{len(slots)}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Tulis ke video (pakai resolusi asli)
        writer.write(vis)

        # Tampilkan dengan scaling seperti kode CCTV
        if SHOW:
            h_disp, w_disp = vis.shape[:2]
            scale = min(MAX_WIDTH / w_disp, MAX_HEIGHT / h_disp)
            new_w = int(w_disp * scale)
            new_h = int(h_disp * scale)
            vis_resized = cv2.resize(vis, (new_w, new_h))

            cv2.imshow("CCTV Hikvision", vis_resized)
            key = cv2.waitKey(1) & 0xFF
            # Bisa keluar dengan 'q' atau ESC
            if key in (ord('q'), 27):
                break

    # 10. Cleanup dan Simpan CSV
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    
    pd.DataFrame(rows).to_csv(OUT_CSV_PATH, index=False)

    print(f"\n[DONE] {frame_idx} frames diproses dalam {time.time()-t0:.1f} detik.")
    print(f"- Video Output: {OUT_VIDEO_PATH}")
    print(f"- Data CSV    : {OUT_CSV_PATH}")

if __name__ == "__main__":
    main()
