from ultralytics import YOLO

# Load a pre-trained YOLOv8 model (you can change to yolov8s.pt or yolov8m.pt for larger models)
model = YOLO("yolov8n.pt")

# Train the model using your custom dataset
model.train(data="dataset.yaml", epochs=50, imgsz=640, batch=16)
