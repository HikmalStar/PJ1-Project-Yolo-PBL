from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=416,
        batch=4,
        device=0,
        workers=0,
        project="hasil_praktik",
        name="E1_pretrained",
        exist_ok=True,
        pretrained=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
