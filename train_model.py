from ultralytics import YOLO

def main():
    # 1️⃣ Đường dẫn tới file data.yaml
    data_path = "./data.yaml"

    # 2️⃣ Dùng model nhỏ (CPU chạy ổn)
    model = YOLO("./yolo11n.pt")   # hoặc yolov8n.pt

    # 3️⃣ Train mô hình
    results = model.train(
        data=data_path,
        epochs=20,          # giảm số epoch để CPU chạy nhanh hơn
        imgsz=640,
        batch=8,            # nhỏ lại để tiết kiệm RAM
        name="driver_drowsiness_cpu",
        pretrained=True,
        device=0,           # dùng CPU, đổi thành 'cpu' nếu cần
        workers=0           # 🔥 quan trọng: tránh lỗi multiprocessing trên Windows
    )

    print("✅ Training hoàn tất!")
    print("📁 Model lưu tại:", results.save_dir)


if __name__ == "__main__":
    main()
