"""Menyimpan kotak referensi tiap slot dari foto mobil yang parkir rapi.

Cara pakai:
1. Salin tiga frame mentah (2560x1440) ke folder ini dengan nama ref_s1.jpg, ref_s2.jpg, ref_s3.jpg.
   Isi tiap foto: mobil parkir rapi di slot tersebut dan tidak ada mobil lain.
2. Jalankan:  python buat_referensi.py
3. Hasilnya: referensi_slot.json (dipakai deteksi_dashboard.py) dan referensi_slot.jpg (untuk dicek mata).
"""
import json
import cv2
import numpy as np
from ultralytics import YOLO

MODEL = "best.pt"
CONF = 0.5
FOTO = {"S1": "ref_s1.jpg", "S2": "ref_s2.jpg", "S3": "ref_s3.jpg"}
LATAR = "foto_kosong.jpg"          # foto semua slot kosong, hanya untuk gambar pemeriksaan
KELUAR_JSON = "referensi_slot.json"
KELUAR_GAMBAR = "referensi_slot.jpg"
WARNA = {"S1": (255, 160, 40), "S2": (60, 200, 255), "S3": (120, 255, 120)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gabung = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / gabung if gabung > 0 else 0.0


model = YOLO(MODEL)
referensi = {}

for slot, nama in FOTO.items():
    gambar = cv2.imread(nama)
    if gambar is None:
        raise SystemExit(f"Foto {nama} tidak ditemukan. Salin frame mentah ke folder ini dan beri nama {nama}.")
    if gambar.shape[:2] != (1440, 2560):
        raise SystemExit(f"{nama} berukuran {gambar.shape[1]}x{gambar.shape[0]}, harus 2560x1440 "
                         "(frame mentah dari kamera, bukan gambar dashboard atau hasil kirim WhatsApp).")

    hasil = model.predict(gambar, imgsz=640, conf=CONF, verbose=False)[0]
    kotak = hasil.boxes.xyxy.cpu().numpy()
    skor = hasil.boxes.conf.cpu().numpy()
    if len(kotak) == 0:
        raise SystemExit(f"Tidak ada mobil terdeteksi di {nama}.")
    if len(kotak) > 1:
        print(f"PERINGATAN: {nama} berisi {len(kotak)} mobil. Dipakai yang terbesar; "
              f"pastikan hanya mobil di {slot} yang ada di foto.")

    luas = (kotak[:, 2] - kotak[:, 0]) * (kotak[:, 3] - kotak[:, 1])
    k = int(np.argmax(luas))
    referensi[slot] = [round(float(v), 1) for v in kotak[k]]
    print(f"{slot}: kotak {referensi[slot]}  confidence {skor[k]:.2f}  ({nama})")

with open(KELUAR_JSON, "w", encoding="utf-8") as f:
    json.dump({"referensi": referensi, "sumber": FOTO}, f, indent=2)
print(f"\nTersimpan: {KELUAR_JSON}")

print("\nIoU antar kotak referensi (sebaiknya kecil di luar diagonal):")
daftar = list(referensi)
print("      " + "  ".join(f"{s:>5}" for s in daftar))
for a in daftar:
    print(f"{a:>5} " + "  ".join(f"{iou(referensi[a], referensi[b]):5.2f}" for b in daftar))

gambar = cv2.imread(LATAR)
if gambar is None or gambar.shape[:2] != (1440, 2560):
    gambar = cv2.imread(FOTO["S1"])
for slot, (x1, y1, x2, y2) in referensi.items():
    cv2.rectangle(gambar, (int(x1), int(y1)), (int(x2), int(y2)), WARNA[slot], 6)
    cv2.putText(gambar, f"ref {slot}", (int(x1) + 14, int(y1) + 60 if y1 < 80 else int(y1) + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, WARNA[slot], 5, cv2.LINE_AA)
cv2.imwrite(KELUAR_GAMBAR, gambar)
print(f"Gambar pemeriksaan: {KELUAR_GAMBAR}")