import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
import cv2
import numpy as np
from ultralytics import YOLO

# ---------- PENGATURAN ----------
URL = "rtsp://cctvsb:22222222@192.168.1.2:554/stream1"  # samakan dengan tes_rtsp.py
MODEL = "best.pt"
CONF = 0.5       # ambang confidence deteksi
IOU_MIN = 0.5    # ambang IoU slot terisi (sesuai BAB III)
SKALA = 0.5      # ukuran jendela tampilan

SLOT = [[(410, 52), (1398, 60), (1634, 312), (450, 406)],
        [(504, 598), (1748, 454), (2070, 852), (784, 1376)],
        [(1632, 104), (1878, 150), (2340, 684), (2206, 744)]]

HIJAU, MERAH, BIRU = (0, 200, 0), (0, 0, 255), (255, 200, 0)
# --------------------------------

model = YOLO(MODEL)
slot_poly = [cv2.convexHull(np.array(s, dtype=np.float32)) for s in SLOT]
slot_luas = [cv2.contourArea(p) for p in slot_poly]

def hitung(box, i):
    x1, y1, x2, y2 = box
    kotak = cv2.convexHull(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32))
    inter, _ = cv2.intersectConvexConvex(slot_poly[i], kotak)
    union = slot_luas[i] + (x2 - x1) * (y2 - y1) - inter
    iou = inter / union if union > 0 else 0.0
    tutupan = inter / slot_luas[i]   # bagian slot yang tertutup mobil (untuk kalibrasi)
    return iou, tutupan

cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    raise SystemExit("Gagal membuka stream, cek URL, WiFi, dan akun kamera")

nomor = 0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Frame gagal dibaca")
        break

    hasil = model.predict(frame, imgsz=640, conf=CONF, verbose=False)[0]
    boxes = hasil.boxes.xyxy.cpu().numpy()
    confs = hasil.boxes.conf.cpu().numpy()

    status = []
    for i in range(len(SLOT)):
        nilai = [hitung(b, i) for b in boxes]
        iou = max([n[0] for n in nilai], default=0.0)
        tut = max([n[1] for n in nilai], default=0.0)
        status.append((iou >= IOU_MIN, iou, tut))

    for b, c in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), BIRU, 4)
        cv2.putText(frame, f"car {c:.2f}", (x1, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, BIRU, 3)

    for i, (terisi, iou, tut) in enumerate(status):
        warna = MERAH if terisi else HIJAU
        pts = np.array(SLOT[i], np.int32)
        cv2.polylines(frame, [pts], True, warna, 8)
        teks = f"S{i+1} {'TERISI' if terisi else 'KOSONG'} IoU {iou:.2f} Tutup {tut:.2f}"
        cv2.putText(frame, teks, (int(pts[0][0]) + 10, int(pts[0][1]) + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, warna, 3)

    n_terisi = sum(1 for s in status if s[0])
    cv2.rectangle(frame, (1560, 1330), (2560, 1440), (0, 0, 0), -1)
    cv2.putText(frame, f"Kosong: {len(SLOT) - n_terisi}   Terisi: {n_terisi}", (1590, 1405),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)

    cv2.imshow("Smart Parking", cv2.resize(frame, None, fx=SKALA, fy=SKALA))
    tombol = cv2.waitKey(1) & 0xFF
    if tombol == ord("s"):
        nomor += 1
        cv2.imwrite(f"hasil_{nomor}.jpg", frame)
        print("Tersimpan: hasil_%d.jpg" % nomor)
    if tombol == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()