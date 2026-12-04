from ultralytics import YOLO

model = YOLO("best.pt")
hasil = model.predict("foto_tes.jpg", conf=0.5, save=True)
print(hasil[0].boxes.xyxy)
print(hasil[0].boxes.conf)