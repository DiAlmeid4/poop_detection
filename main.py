from ultralytics import YOLO
# Load a model
model = YOLO("yolo26n-obb.yaml").load("yolo26n-obb.pt")  # build from YAML and transfer weights


# Train the model
results = model.train(data="dataset.yaml", epochs=100, imgsz=640)

model.predict("img/img_test/IMG_5315.jpg")