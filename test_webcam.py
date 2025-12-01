import cv2

# URL RTSP CCTV kamu
url = "rtsp://admin:TPT2025!@167.205.48.183/"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("Gagal membuka stream. Cek URL, username/password, atau jaringan.")
    exit()

# Biar window bisa di-resize
cv2.namedWindow("CCTV Hikvision", cv2.WINDOW_NORMAL)

# Batas maksimal ukuran window (px)
MAX_WIDTH = 1920
MAX_HEIGHT = 1080

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari stream.")
        break

    h, w = frame.shape[:2]

    # Hitung skala supaya muat di MAX_WIDTH x MAX_HEIGHT
    scale = min(MAX_WIDTH / w, MAX_HEIGHT / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    frame_resized = cv2.resize(frame, (new_w, new_h))

    cv2.imshow("CCTV Hikvision", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
