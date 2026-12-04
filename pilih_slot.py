import cv2

SKALA = 0.5  # gambar ditampilkan setengah ukuran agar muat di layar

gambar = cv2.imread("foto_kosong.jpg")
if gambar is None:
    raise SystemExit("Foto tidak ditemukan, cek nama file dan lokasinya")

print("Ukuran foto (tinggi, lebar):", gambar.shape[:2])
if gambar.shape[:2] != (1440, 2560):
    raise SystemExit("Ukuran foto bukan 2560x1440, koordinat akan meleset. Pakai foto asli dari aplikasi Tapo atau frame RTSP.")

tampil = cv2.resize(gambar, None, fx=SKALA, fy=SKALA)
titik, slot = [], []

def klik(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(slot) < 3:
        titik.append((int(x / SKALA), int(y / SKALA)))  # simpan dalam ukuran asli
        cv2.circle(tampil, (x, y), 5, (0, 0, 255), -1)
        if len(titik) == 4:
            slot.append(list(titik))
            pts = [(int(a * SKALA), int(b * SKALA)) for a, b in titik]
            for i in range(4):
                cv2.line(tampil, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)
            titik.clear()

cv2.namedWindow("Pilih slot")
cv2.setMouseCallback("Pilih slot", klik)

while True:
    cv2.imshow("Pilih slot", tampil)
    if cv2.waitKey(20) & 0xFF == ord("q") or len(slot) == 3:
        cv2.waitKey(1000)
        break

cv2.destroyAllWindows()
print("SLOT =", slot)