import os
import json
import time
import threading
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
import cv2
import numpy as np
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

# ---------- PENGATURAN ----------
URL = "rtsp://cctvsb:22222222@192.168.1.2:554/stream1"  # samakan dengan tes_rtsp.py
MODEL = "best.pt"
CONF = 0.5                 # ambang confidence deteksi
JEDA_DETEKSI = 0.5         # jeda antar deteksi (detik); makin besar makin ringan untuk laptop

JUDUL = "Smart Parking"
SUBJUDUL = "Area parkir uji  ·  Tapo C320WS"
DEBUG = True               # angka uji di panel kanan (tombol d untuk hidup/mati)
TAMPIL_KOTAK = True        # sudut-sudut penanda mobil di video
SKALA_TAMPIL = 0.6         # ukuran jendela; naikkan jika layar besar, turunkan jika terpotong

METODE = "referensi"       # penentu status slot: "referensi", "iou", "titik", "dasar", atau "isi"
REF_IOU_MIN = 0.5          # metode "referensi": minimal IoU terhadap kotak referensi slot
BERKAS_REFERENSI = "referensi_slot.json"   # dibuat oleh buat_referensi.py
IOU_MIN = 0.5              # metode "iou"
DASAR_TINGGI = 0.3         # metode "dasar": bagian bawah kotak mobil yang dipakai (30%)
DASAR_MIN = 0.5            # metode "dasar": minimal bagian dasar yang masuk slot
ISI_MIN = 0.5              # metode "isi": minimal bagian kotak mobil yang berada di dalam slot

SLOT = [[(410, 52), (1398, 60), (1634, 312), (450, 406)],
        [(504, 598), (1748, 454), (2070, 852), (784, 1376)],
        [(1632, 104), (1878, 150), (2340, 684), (2206, 744)]]
# --------------------------------

# ---------- TATA LETAK ----------
REF_W = 2560                       # lebar frame saat slot ditentukan
W_CAM, H_CAM = 1280, 720
F = W_CAM / REF_W
M, HEADER_H, PANEL_W = 24, 88, 360
LEBAR = M + W_CAM + M + PANEL_W + M
TINGGI = HEADER_H + H_CAM + M

# ---------- WARNA (RGB) ----------
BG, CARD, GARIS = (15, 23, 42), (30, 41, 59), (51, 65, 85)
TEKS, REDUP, PUTIH = (241, 245, 249), (148, 163, 184), (255, 255, 255)
HIJAU, MERAH = (34, 197, 94), (239, 68, 68)

def bgr(c):
    return (c[2], c[1], c[0])

# ---------- GEOMETRI SLOT ----------
def poligon(pts):
    return cv2.convexHull(np.array(pts, dtype=np.float32))

slot_poly = [poligon(s) for s in SLOT]
slot_luas = [cv2.contourArea(p) for p in slot_poly]
SLOT_TAMPIL = [(np.array(s, np.float32) * F).astype(np.int32) for s in SLOT]

def iou_kotak(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gabung = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / gabung if gabung > 0 else 0.0

def muat_referensi():
    try:
        with open(BERKAS_REFERENSI, encoding="utf-8") as f:
            data = json.load(f)["referensi"]
        return [[float(v) for v in data[f"S{i + 1}"]] for i in range(len(SLOT))]
    except (OSError, KeyError, ValueError):
        return None

REFERENSI = muat_referensi()
if METODE == "referensi" and REFERENSI is None:
    print(f"PERINGATAN: {BERKAS_REFERENSI} belum ada. Jalankan buat_referensi.py dulu. "
          "Sementara dipakai metode 'dasar'.")
    METODE = "dasar"

def ukur(box, i):
    x1, y1, x2, y2 = [float(v) for v in box]
    kotak_mobil = poligon([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    inter, _ = cv2.intersectConvexConvex(slot_poly[i], kotak_mobil)
    luas_kotak = (x2 - x1) * (y2 - y1)
    iou = inter / (slot_luas[i] + luas_kotak - inter) if inter > 0 else 0.0
    tutup = inter / slot_luas[i]
    titik = cv2.pointPolygonTest(slot_poly[i], ((x1 + x2) / 2, y2), False) >= 0
    y_dasar = y2 - (y2 - y1) * DASAR_TINGGI
    dasar_poly = poligon([[x1, y_dasar], [x2, y_dasar], [x2, y2], [x1, y2]])
    luas_dasar = (x2 - x1) * (y2 - y_dasar)
    inter_d, _ = cv2.intersectConvexConvex(slot_poly[i], dasar_poly)
    dasar = inter_d / luas_dasar if luas_dasar > 0 else 0.0
    isi = inter / luas_kotak if luas_kotak > 0 else 0.0   # bagian kotak mobil yang masuk slot
    return iou, tutup, titik, dasar, isi

def tentukan_status(boxes):
    status = []
    for i in range(len(SLOT)):
        nilai = [ukur(b, i) for b in boxes]
        iou = max([n[0] for n in nilai], default=0.0)
        tut = max([n[1] for n in nilai], default=0.0)
        tik = any(n[2] for n in nilai)
        das = max([n[3] for n in nilai], default=0.0)
        isi = max([n[4] for n in nilai], default=0.0)
        ref = max([iou_kotak(b, REFERENSI[i]) for b in boxes], default=0.0) if REFERENSI else 0.0
        if METODE == "referensi":
            terisi = ref >= REF_IOU_MIN
        elif METODE == "iou":
            terisi = iou >= IOU_MIN
        elif METODE == "titik":
            terisi = tik
        elif METODE == "isi":
            terisi = isi >= ISI_MIN
        else:
            terisi = das >= DASAR_MIN
        status.append((terisi, iou, tut, tik, das, isi, ref))
    return status

# ---------- FONT ----------
_FONT = {}
def font(ukuran, tebal=False):
    kunci = (ukuran, tebal)
    if kunci not in _FONT:
        if tebal:
            kandidat = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                        "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        else:
            kandidat = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                        "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
        f = None
        for path in kandidat:
            try:
                f = ImageFont.truetype(path, ukuran)
                break
            except OSError:
                pass
        _FONT[kunci] = f if f is not None else ImageFont.load_default(ukuran)
    return _FONT[kunci]

# ---------- ALAT GAMBAR ----------
def rrect(img, x1, y1, x2, y2, r, warna):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    r = int(min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), warna, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), warna, -1, cv2.LINE_AA)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, warna, -1, cv2.LINE_AA)

def kartu(img, x1, y1, x2, y2, r=18):
    rrect(img, x1, y1, x2, y2, r, bgr(GARIS))
    rrect(img, x1 + 1, y1 + 1, x2 - 1, y2 - 1, r - 1, bgr(CARD))

def t(antrian, x, y, s, ukuran, warna, tebal=False, jangkar="ls"):
    antrian.append((x, y, s, ukuran, warna, tebal, jangkar))

def sudut(img, x1, y1, x2, y2, warna, panjang=26, tebal=3):
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * panjang, y), warna, tebal, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * panjang), warna, tebal, cv2.LINE_AA)

def teks_pada(img, antrian):
    """Menggambar semua teks pada gambar kecil dengan Pillow, lalu mengembalikannya sebagai BGR."""
    gambar = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    pena = ImageDraw.Draw(gambar)
    for x, y, s, ukuran, warna, tebal, jangkar in antrian:
        pena.text((x, y), s, font=font(ukuran, tebal), fill=warna, anchor=jangkar)
    return cv2.cvtColor(np.array(gambar), cv2.COLOR_RGB2BGR)

# ---------- SPRITE (label kecil dibuat sekali, dipakai berulang) ----------
_SPRITE = {}

def sprite_pil(s, warna_bg, warna_teks=PUTIH, ukuran=17, tebal=True, tinggi=34):
    kunci = ("pil", s, warna_bg, warna_teks, ukuran, tebal, tinggi)
    if kunci not in _SPRITE:
        w = int(font(ukuran, tebal).getlength(s)) + (30 if tinggi >= 30 else 20)
        warna = np.zeros((tinggi, w, 3), np.uint8)
        warna[:] = bgr(warna_bg)
        alpha = np.zeros((tinggi, w), np.uint8)
        rrect(alpha, 0, 0, w - 1, tinggi - 1, tinggi // 2, 255)
        gambar = Image.fromarray(cv2.cvtColor(warna, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(gambar).text((w / 2, tinggi / 2), s, font=font(ukuran, tebal),
                                    fill=warna_teks, anchor="mm")
        _SPRITE[kunci] = (cv2.cvtColor(np.array(gambar), cv2.COLOR_RGB2BGR),
                          (alpha.astype(np.float32) / 255.0)[..., None])
    return _SPRITE[kunci]

def sprite_teks(s, warna, ukuran=13):
    kunci = ("teks", s, warna, ukuran)
    if kunci not in _SPRITE:
        f = font(ukuran)
        w, h = int(f.getlength(s)) + 4, ukuran + 8
        alpha = Image.new("L", (w, h), 0)
        ImageDraw.Draw(alpha).text((2, 2), s, font=f, fill=255)
        warna_img = np.zeros((h, w, 3), np.uint8)
        warna_img[:] = bgr(warna)
        _SPRITE[kunci] = (warna_img, (np.array(alpha).astype(np.float32) / 255.0)[..., None])
    return _SPRITE[kunci]

def tempel(dasar, sp, x, y):
    gambar, alpha = sp
    h, w = gambar.shape[:2]
    x, y = int(x), int(y)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dasar.shape[1]), min(y + h, dasar.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    g = gambar[y0 - y:y1 - y, x0 - x:x1 - x]
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = dasar[y0:y1, x0:x1]
    dasar[y0:y1, x0:x1] = (g * a + roi * (1 - a)).astype(np.uint8)

# ---------- LATAR STATIS DAN SUDUT MEMBULAT (dibuat sekali) ----------
H_HEAD = HEADER_H - 2
PX, PY = M + W_CAM + M, HEADER_H

def buat_latar():
    latar = np.full((TINGGI, LEBAR, 3), bgr(BG), np.uint8)
    rrect(latar, M - 2, HEADER_H - 2, M + W_CAM + 2, HEADER_H + H_CAM + 2, 20, bgr(GARIS))
    return latar

LATAR = buat_latar()

def buat_sudut(r=20):
    mask = np.zeros((H_CAM, W_CAM), np.uint8)
    rrect(mask, 0, 0, W_CAM - 1, H_CAM - 1, 18, 255)
    mask = (mask.astype(np.float32) / 255.0)[..., None]
    daftar = []
    for ys, xs in ((slice(0, r), slice(0, r)), (slice(0, r), slice(W_CAM - r, W_CAM)),
                   (slice(H_CAM - r, H_CAM), slice(0, r)), (slice(H_CAM - r, H_CAM), slice(W_CAM - r, W_CAM))):
        cs = (slice(HEADER_H + ys.start, HEADER_H + ys.stop), slice(M + xs.start, M + xs.stop))
        daftar.append((cs, mask[ys, xs], LATAR[cs].astype(np.float32)))
    return daftar

SUDUT = buat_sudut()

# ---------- BAGIAN YANG JARANG BERUBAH (di-cache) ----------
def bangun_header(waktu, info):
    img = np.full((H_HEAD, LEBAR, 3), bgr(BG), np.uint8)
    antrian = []
    t(antrian, M, 34, JUDUL, 32, TEKS, True, "lm")
    t(antrian, M, 66, SUBJUDUL, 18, REDUP, False, "lm")
    fw = font(20).getlength(waktu)
    t(antrian, LEBAR - M, 44, waktu, 20, REDUP, False, "rm")
    if info:
        t(antrian, LEBAR - M, 75, info, 15, REDUP, False, "rm")
    x2 = LEBAR - M - fw - 24
    kartu(img, x2 - 96, 26, x2, 62, 18)
    cv2.circle(img, (int(x2 - 96 + 24), 44), 6, bgr(MERAH), -1, cv2.LINE_AA)
    t(antrian, x2 - 96 + 40, 44, "LIVE", 17, TEKS, True, "lm")
    return teks_pada(img, antrian)

def bangun_panel(status):
    img = np.full((H_CAM + 2, PANEL_W + 2, 3), bgr(BG), np.uint8)
    antrian = []
    n_total = len(status)
    n_terisi = sum(1 for s in status if s[0])
    n_kosong = n_total - n_terisi

    # kartu A: jumlah slot kosong
    kartu(img, 0, 0, PANEL_W, 215)
    t(antrian, 24, 38, "SLOT KOSONG", 15, REDUP, True)
    angka = str(n_kosong)
    t(antrian, 24, 120, angka, 84, HIJAU if n_kosong > 0 else MERAH, True)
    t(antrian, 24 + font(84, True).getlength(angka) + 12, 120, f"/ {n_total}", 36, REDUP)
    gap = 8
    seg = (PANEL_W - 48 - gap * (n_total - 1)) / n_total
    for i, st in enumerate(status):
        sx = 24 + i * (seg + gap)
        rrect(img, sx, 146, sx + seg, 160, 7, bgr(MERAH if st[0] else HIJAU))
    t(antrian, 24, 192, f"Terisi {n_terisi}   ·   Total {n_total}", 17, REDUP)

    # kartu C: legenda (bawah)
    yc = H_CAM - 108
    kartu(img, 0, yc, PANEL_W, H_CAM)
    cv2.circle(img, (34, yc + 28), 7, bgr(MERAH), -1, cv2.LINE_AA)
    t(antrian, 48, yc + 34, "Terisi", 17, TEKS)
    cv2.circle(img, (140, yc + 28), 7, bgr(HIJAU), -1, cv2.LINE_AA)
    t(antrian, 154, yc + 34, "Kosong", 17, TEKS)
    t(antrian, 24, yc + 66, f"Metode: {METODE}", 15, REDUP)
    t(antrian, 24, yc + 90, "q keluar  ·  s simpan  ·  d angka uji", 15, REDUP)

    # kartu B: status per slot
    yb = 231
    kartu(img, 0, yb, PANEL_W, yc - 16)
    t(antrian, 24, yb + 36, "STATUS SLOT", 15, REDUP, True)
    tinggi_baris = min(92 if DEBUG else 72, (yc - 16 - yb - 56) / max(len(status), 1))
    for i, st in enumerate(status):
        ry = yb + 56 + i * tinggi_baris
        warna = MERAH if st[0] else HIJAU
        cv2.circle(img, (34, int(ry + 14)), 7, bgr(warna), -1, cv2.LINE_AA)
        t(antrian, 52, ry + 21, f"Slot {i + 1}", 22, TEKS, True)
        t(antrian, PANEL_W - 24, ry + 21, "Terisi" if st[0] else "Kosong", 22, warna, True, "rs")
        if DEBUG:
            t(antrian, 52, ry + 46, f"Ref {st[6]:.2f}  ·  Isi {st[5]:.2f}  ·  Titik {'Y' if st[3] else 'T'}", 15, REDUP)
            t(antrian, 52, ry + 68, f"Dasar {st[4]:.2f}  ·  IoU {st[1]:.2f}  ·  Tutup {st[2]:.2f}", 15, REDUP)
    return teks_pada(img, antrian)

_CACHE = {"header": (None, None), "panel": (None, None)}

def ambil_header(info):
    kunci = (datetime.now().strftime("%Y-%m-%d  %H:%M:%S"), info if DEBUG else "")
    if _CACHE["header"][0] != kunci:
        _CACHE["header"] = (kunci, bangun_header(*kunci))
    return _CACHE["header"][1]

def ambil_panel(status):
    kunci = (tuple((s[0], round(s[1], 2), round(s[2], 2), s[3], round(s[4], 2), round(s[5], 2), round(s[6], 2))
                   for s in status), DEBUG, METODE)
    if _CACHE["panel"][0] != kunci:
        _CACHE["panel"] = (kunci, bangun_panel(status))
    return _CACHE["panel"][1]

# ---------- TAMPILAN DASHBOARD ----------
def render(frame, boxes, confs, status, info=""):
    # video + lapisan slot
    kamera = cv2.resize(frame, (W_CAM, H_CAM), interpolation=cv2.INTER_AREA)
    lapisan = kamera.copy()
    for p, st in zip(SLOT_TAMPIL, status):
        cv2.fillPoly(lapisan, [p], bgr(MERAH if st[0] else HIJAU))
    kamera = cv2.addWeighted(lapisan, 0.30, kamera, 0.70, 0)
    for p, st in zip(SLOT_TAMPIL, status):
        cv2.polylines(kamera, [p], True, bgr(MERAH if st[0] else HIJAU), 2, cv2.LINE_AA)

    if TAMPIL_KOTAK:
        for b, c in zip(boxes, confs):
            x1, y1, x2, y2 = [int(v * F) for v in b]
            sudut(kamera, x1 + 2, y1 + 2, x2 - 2, y2 - 2, bgr(PUTIH))
            if DEBUG and METODE == "titik":
                cv2.circle(kamera, ((x1 + x2) // 2, y2 - 2), 7, bgr(MERAH), -1, cv2.LINE_AA)
            tag = sprite_pil(f"car {c * 100:.0f}%", CARD, TEKS, 15, False, 26)
            tempel(kamera, tag, x1 + 2, y1 - 30 if y1 > 40 else y1 + 12)

    if DEBUG and REFERENSI:
        for i, r in enumerate(REFERENSI):
            rx1, ry1, rx2, ry2 = [int(v * F) for v in r]
            cv2.rectangle(kamera, (rx1, ry1), (rx2, ry2), bgr(REDUP), 1, cv2.LINE_AA)
            tempel(kamera, sprite_teks(f"ref S{i + 1}", REDUP), rx1 + 4, max(ry1, 0) + 4)

    for i, (p, st) in enumerate(zip(SLOT_TAMPIL, status)):
        cx, cy = p.mean(axis=0)
        sp = sprite_pil(f"S{i + 1}  {'Terisi' if st[0] else 'Kosong'}", MERAH if st[0] else HIJAU)
        h, w = sp[0].shape[:2]
        tempel(kamera, sp, min(max(cx - w / 2, 10), W_CAM - w - 10), min(max(cy - h / 2, 10), H_CAM - h - 10))

    # rakit kanvas dari bagian-bagian siap pakai
    canvas = LATAR.copy()
    canvas[0:H_HEAD, :] = ambil_header(info)
    panel = ambil_panel(status)
    canvas[PY:PY + panel.shape[0], PX:PX + panel.shape[1]] = panel
    canvas[HEADER_H:HEADER_H + H_CAM, M:M + W_CAM] = kamera
    for cs, m, latar in SUDUT:                      # sudut video dibulatkan
        canvas[cs] = (canvas[cs].astype(np.float32) * m + latar * (1 - m)).astype(np.uint8)
    return canvas

# ---------- PEMBACA STREAM DAN PENDETEKSI (THREAD TERPISAH) ----------
class PembacaTerbaru:
    """Membaca stream terus-menerus dan hanya menyimpan frame TERBARU,
    sehingga frame lama tidak menumpuk dan menimbulkan delay."""

    def __init__(self, url):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.frame = None
        self.nomor = 0
        self.jalan = self.cap.isOpened()
        self.kunci = threading.Lock()
        self.utas = threading.Thread(target=self._baca, daemon=True)
        if self.jalan:
            self.utas.start()

    def _baca(self):
        while self.jalan:
            ok, frame = self.cap.read()
            if not ok:
                self.jalan = False
                break
            with self.kunci:
                self.frame = frame
                self.nomor += 1

    def ambil(self):
        with self.kunci:
            return self.frame, self.nomor

    def tutup(self):
        self.jalan = False
        if self.utas.is_alive():
            self.utas.join(timeout=2)
        self.cap.release()


class PendeteksiLatar:
    """Menjalankan YOLO di thread terpisah pada frame terbaru, paling cepat sekali per JEDA_DETEKSI."""

    def __init__(self, pembaca, model):
        self.pembaca = pembaca
        self.model = model
        kosong = np.zeros((0, 4), np.float32)
        self.hasil = (kosong, np.zeros(0, np.float32), tentukan_status(kosong), 0.0)
        self.kunci = threading.Lock()
        self.jalan = True
        self.utas = threading.Thread(target=self._loop, daemon=True)
        self.utas.start()

    def _loop(self):
        terakhir = -1
        while self.jalan:
            frame, no = self.pembaca.ambil()
            if frame is None or no == terakhir:
                time.sleep(0.02)
                continue
            terakhir = no
            t0 = time.time()
            keluaran = self.model.predict(frame, imgsz=640, conf=CONF, verbose=False)[0]
            boxes = keluaran.boxes.xyxy.cpu().numpy()
            confs = keluaran.boxes.conf.cpu().numpy()
            status = tentukan_status(boxes)
            with self.kunci:
                self.hasil = (boxes, confs, status, time.time() - t0)
            time.sleep(JEDA_DETEKSI)

    def ambil(self):
        with self.kunci:
            return self.hasil

    def tutup(self):
        self.jalan = False
        self.utas.join(timeout=3)


# ---------- PROGRAM UTAMA ----------
def main():
    global DEBUG
    import socket
    from urllib.parse import urlparse
    alamat = urlparse(URL)
    try:
        socket.create_connection((alamat.hostname, alamat.port or 554), timeout=3).close()
    except OSError:
        raise SystemExit(f"Kamera tidak merespons di {alamat.hostname}:{alamat.port or 554}. "
                         "Ini masalah jaringan atau kamera, bukan akun. "
                         "Cabut listrik kamera 10 detik, lalu coba lagi.")
    from ultralytics import YOLO
    model = YOLO(MODEL)

    pembaca = PembacaTerbaru(URL)
    if not pembaca.jalan:
        raise SystemExit("Gagal membuka stream, cek URL, WiFi, dan akun kamera")
    detektor = PendeteksiLatar(pembaca, model)

    nomor, peringatan, nomor_terakhir = 0, False, -1
    canvas = frame_tampil = None
    waktu_fps, jumlah, fps = time.time(), 0, 0.0

    while True:
        if not pembaca.jalan:
            print("Stream terputus. Jalankan ulang program setelah kamera tersambung kembali.")
            break
        frame, no = pembaca.ambil()
        if frame is None:
            cv2.waitKey(20)
            continue
        if frame.shape[1] != REF_W and not peringatan:
            print("PERINGATAN: lebar frame bukan 2560, koordinat slot tidak akan cocok")
            peringatan = True

        if no != nomor_terakhir:
            nomor_terakhir = no
            boxes, confs, status, lama = detektor.ambil()
            info = f"{fps:.0f} fps  ·  deteksi {lama * 1000:.0f} ms"
            canvas = render(frame, boxes, confs, status, info)
            frame_tampil = frame
            cv2.imshow("Smart Parking", cv2.resize(canvas, None, fx=SKALA_TAMPIL, fy=SKALA_TAMPIL,
                                                   interpolation=cv2.INTER_AREA))
            jumlah += 1
            if time.time() - waktu_fps >= 1.0:
                fps = jumlah / (time.time() - waktu_fps)
                jumlah, waktu_fps = 0, time.time()

        tombol = cv2.waitKey(10) & 0xFF
        if tombol == ord("s") and canvas is not None:
            nomor += 1
            cv2.imwrite(f"dashboard_{nomor}.jpg", canvas)
            cv2.imwrite(f"frame_{nomor}.jpg", frame_tampil)
            print(f"Tersimpan: dashboard_{nomor}.jpg dan frame_{nomor}.jpg")
        if tombol == ord("d"):
            DEBUG = not DEBUG
        if tombol == ord("q"):
            break

    detektor.tutup()
    pembaca.tutup()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()