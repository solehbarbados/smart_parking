import cv2

url = "rtsp://cctvsb:22222222@192.168.1.2:554/stream1"
cap = cv2.VideoCapture(url)
ok, frame = cap.read()
cap.release()

if ok:
    cv2.imwrite("frame_rtsp.jpg", frame)
    print("Berhasil, ukuran frame:", frame.shape)
else:
    print("Gagal membaca stream")