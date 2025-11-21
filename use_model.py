# Real-time Drowsiness Detection with YOLOv11
# Module phát hiện tình trạng buồn ngủ của tài xế theo thời gian thực

from ultralytics import YOLO
import cv2
import threading
import time
from gtts import gTTS
import pygame
import os
import tempfile

# Khởi tạo pygame mixer để phát âm thanh cảnh báo
pygame.mixer.init()

# Biến lưu đường dẫn file âm thanh cảnh báo
alert_audio_file = None

def create_alert_audio():
    """Tạo file âm thanh cảnh báo tiếng Việt (chỉ tạo một lần)"""
    global alert_audio_file
    try:
        temp_dir = tempfile.gettempdir()
        alert_audio_file = os.path.join(temp_dir, "drowsiness_alert.mp3")
        
        if not os.path.exists(alert_audio_file):
            tts = gTTS(text="Cảnh báo! Bạn đang buồn ngủ. Hãy nghỉ ngơi", lang='vi', slow=False)
            tts.save(alert_audio_file)
            print(f"Đã tạo file âm thanh: {alert_audio_file}")
    except Exception as e:
        print(f"Lỗi tạo file âm thanh: {e}")

def play_alert_sound():
    """Phát âm thanh cảnh báo bằng giọng nói tiếng Việt"""
    global alert_audio_file
    try:
        if alert_audio_file and os.path.exists(alert_audio_file):
            pygame.mixer.music.load(alert_audio_file)
            pygame.mixer.music.play()
    except Exception as e:
        print(f"Lỗi phát âm thanh: {e}")

def detect_drowsiness(video_source=0):
    """
    Phát hiện tình trạng buồn ngủ từ video, ảnh hoặc webcam
    
    Args:
        video_source: Đường dẫn file video/ảnh hoặc 0 cho webcam mặc định
    """
    # Tạo file âm thanh cảnh báo
    print("Đang tạo file âm thanh cảnh báo...")
    create_alert_audio()

    # Tải mô hình YOLOv11 đã huấn luyện
    model_path = "./runs/detect/driver_drowsiness_cpu/weights/best.pt"
    model = YOLO(model_path)

    # Kiểm tra nếu đầu vào là file ảnh
    is_image = False
    if isinstance(video_source, str):
        ext = os.path.splitext(video_source)[1].lower()
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
            is_image = True
    
    # Xử lý file ảnh tĩnh
    if is_image:
        if not os.path.exists(video_source):
            print(f"Không tìm thấy file: {video_source}")
            return
        
        frame = cv2.imread(video_source)
        if frame is None:
            print("Không thể đọc ảnh")
            return
        
        print("Đang nhận diện ảnh...")
        results = model.predict(source=frame, conf=0.5, device=0, verbose=False)
        
        # Vẽ bounding box và label lên ảnh
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                color = (0, 255, 0) if label == "Normal_face" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Hiển thị kết quả
        cv2.imshow("Drowsiness Detection - Image", frame)
        print("Nhấn phím bất kỳ để đóng...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Xử lý video hoặc webcam
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Không thể mở nguồn video: {video_source}")
        return

    # Lấy thông tin FPS của video
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    frame_delay = int(1000 / fps)
    
    print(f"Đang chạy nhận diện (FPS: {fps})... Nhấn 'Q' để thoát")

    # Biến quản lý thời gian cooldown giữa các lần cảnh báo
    last_alert_time = 0
    alert_cooldown = 5.0  # 5 giây giữa mỗi lần cảnh báo

    # Vòng lặp xử lý từng frame
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Đã xử lý xong video" if isinstance(video_source, str) else "Không đọc được frame")
            break

        # Dự đoán trạng thái buồn ngủ trên frame hiện tại
        results = model.predict(
            source=frame,
            conf=0.6,
            device=0,
            verbose=False,
            max_det=10
        )

        # Biến theo dõi phát hiện buồn ngủ
        drowsy_detected = False

        # Vẽ bounding box và label lên frame
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Xác định màu theo trạng thái (xanh: bình thường, đỏ: buồn ngủ)
                color = (0, 255, 0) if label == "Normal_face" else (0, 0, 255)

                # Vẽ bounding box và label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, color, 2)

                # Đánh dấu nếu phát hiện dấu hiệu buồn ngủ
                if label in ["Eyes_closed", "Yawning"]:
                    drowsy_detected = True

        # Kích hoạt cảnh báo nếu phát hiện buồn ngủ và đã qua thời gian cooldown
        current_time = time.time()
        if drowsy_detected and (current_time - last_alert_time) > alert_cooldown:
            # Phát âm thanh cảnh báo trong thread riêng để không làm gián đoạn video
            threading.Thread(target=play_alert_sound, daemon=True).start()
            last_alert_time = current_time
            # Hiển thị cảnh báo trên màn hình
            cv2.putText(frame, "DROWSINESS ALERT!", 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.2, (0, 0, 255), 3)

        # Hiển thị frame
        window_name = "Drowsiness Detection - Webcam" if video_source == 0 else "Drowsiness Detection - Video"
        cv2.imshow(window_name, frame)

        # Nhấn Q hoặc ESC để thoát
        key = cv2.waitKey(frame_delay) & 0xFF
        if key in [ord('q'), ord('Q'), 27]:
            break

    # Giải phóng tài nguyên
    cap.release()
    cv2.destroyAllWindows()
    print("Dừng chương trình.")


if __name__ == "__main__":
    # Chạy phát hiện buồn ngủ với webcam mặc định
    # Có thể truyền đường dẫn video hoặc ảnh: detect_drowsiness("path/to/video.mp4")
    detect_drowsiness()
