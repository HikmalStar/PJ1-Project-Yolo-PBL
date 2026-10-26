from ultralytics import YOLO


def main():
    # E2: arsitektur YOLOv8 nano, tetapi tanpa bobot pretrained
    model = YOLO("yolov8n.yaml")

    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=416,
        batch=4,
        device=0,
        workers=0,
        project="hasil_praktik",
        name="E2_scratch",
        exist_ok=True,
        pretrained=False,
        plots=True,
    )


if __name__ == "__main__":
    main()
