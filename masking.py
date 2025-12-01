import cv2
import json
import numpy as np
from pathlib import Path

# ================== KONFIGURASI SUMBER & OUTPUT ==================
RTSP_URL = "rtsp://admin:TPT2025!@167.205.48.183/"
OUTPUT_JSON = r"D:\Kuliah\Semester 6\TPT\Belajar Opencv_5\slots_cctv3.json"

# ================== AMBIL 1 FRAME DARI CCTV ==================
cap = cv2.VideoCapture(RTSP_URL)
if not cap.isOpened():
    raise SystemExit(f"Gagal membuka stream RTSP: {RTSP_URL}")

print("Mengambil 1 frame dari CCTV...")

ok = False
for _ in range(60):  # coba beberapa kali, kadang frame pertama suka gagal
    ok, frame = cap.read()
    if ok:
        break

cap.release()

if not ok:
    raise SystemExit(f"Gagal membaca frame dari stream: {RTSP_URL}")

H, W = frame.shape[:2]
slots = []
current_points = []
show_help = True

HELP_TEXT = """\
[Parking Slot Annotator - CCTV]
Klik kiri  : tambah titik
ENTER / c  : tutup poligon
u          : undo titik terakhir
d          : hapus slot terakhir
s          : simpan ke slots_cctv.json
q / ESC    : simpan & keluar
"""

def draw_help(img):
    y0 = 110
    pad = 24
    lines = HELP_TEXT.strip().splitlines()
    cv2.rectangle(img, (10, y0-20), (550, y0+pad*len(lines)+10), (0,0,0), -1)
    for i, line in enumerate(lines):
        y = y0 + i*pad
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

def draw_overlay(img, slots, current_points, show_help=True):
    disp = img.copy()

    # gambar slot yg sudah jadi (hijau)
    for i, slot in enumerate(slots, start=1):
        pts = np.array(slot["points"], np.int32)
        cv2.polylines(disp, [pts], True, (0,255,0), 2)
        cx = int(np.mean(pts[:,0])); cy = int(np.mean(pts[:,1]))
        cv2.putText(disp, str(i), (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # gambar slot yg sedang digambar (oranye)
    if current_points:
        pts = np.array(current_points, np.int32)
        cv2.polylines(disp, [pts], False, (0,165,255), 2)
        for (x,y) in current_points:
            cv2.circle(disp, (x,y), 4, (0,165,255), -1)

    if show_help:
        draw_help(disp)

    return disp

def save_json():
    data = {
        "meta": {
            "video_path": RTSP_URL,   # sekarang sumbernya CCTV
            "frame_index": 0,         # tidak relevan untuk RTSP, tapi biar konsisten
            "image_size": [H, W]
        },
        "slots": [
            {"id": i+1, "points": slot["points"]}
            for i, slot in enumerate(slots)
        ]
    }
    json.dump(data, open(OUTPUT_JSON, "w"), indent=2)
    print(f"[✅] Disimpan ke: {OUTPUT_JSON}")

def mouse_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([int(x), int(y)])

# ================== SETUP WINDOW ==================
cv2.namedWindow("Annotate Parking Slots - CCTV", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Annotate Parking Slots - CCTV", min(W,1280), min(H,720))
cv2.setMouseCallback("Annotate Parking Slots - CCTV", mouse_event)

print("Instruksi:\n" + HELP_TEXT)
print(f"Frame dari CCTV: {RTSP_URL}")

# ================== LOOP ANOTASI ==================
while True:
    disp = draw_overlay(frame, slots, current_points, show_help)
    cv2.imshow("Annotate Parking Slots - CCTV", disp)
    key = cv2.waitKey(30) & 0xFF

    if key in (13, ord('c')):      # ENTER atau 'c' untuk close polygon
        if len(current_points) >= 3:
            slots.append({"points": current_points.copy()})
            current_points.clear()
            print(f"Slot ditambahkan. Total slot: {len(slots)}")
        else:
            print("Minimal 3 titik untuk 1 slot!")

    elif key == ord('u'):          # undo titik
        if current_points:
            current_points.pop()
            print("Undo titik terakhir.")
        else:
            print("Tidak ada titik untuk dihapus.")

    elif key == ord('d'):          # hapus slot terakhir
        if slots:
            slots.pop()
            print(f"Slot terakhir dihapus. Sisa slot: {len(slots)}")
        else:
            print("Belum ada slot.")

    elif key == ord('s'):          # simpan
        save_json()

    elif key in (ord('q'), 27):    # q atau ESC
        save_json()
        break

cv2.destroyAllWindows()