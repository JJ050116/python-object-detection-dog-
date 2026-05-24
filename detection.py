from ultralytics import YOLO

# Load model YOLO version 11
# model = YOLO("./runs/detect/train/weights/best.pt")
model = YOLO("./yolo11n.pt")

# File image want to check
results = model("./test/005.jpg")
results[0].show()