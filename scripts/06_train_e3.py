from ultralytics import YOLO


def main():
    # E3: pretrained dengan satu perubahan, imgsz=640
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        project="hasil_praktik",
        name="E3_tuning",
        exist_ok=True,
        pretrained=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
