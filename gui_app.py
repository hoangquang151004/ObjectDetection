import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import cv2
import threading
from datetime import datetime
from ultralytics import YOLO
import time
from gtts import gTTS
import pygame
import os
import tempfile

# Khởi tạo pygame mixer
pygame.mixer.init()
alert_audio_file = None

def create_alert_audio():
    """Tạo file âm thanh cảnh báo"""
    global alert_audio_file
    try:
        temp_dir = tempfile.gettempdir()
        alert_audio_file = os.path.join(temp_dir, "drowsiness_alert.mp3")
        if not os.path.exists(alert_audio_file):
            tts = gTTS(text="Cảnh báo! Bạn đang buồn ngủ. Hãy nghỉ ngơi", lang='vi', slow=False)
            tts.save(alert_audio_file)
    except Exception as e:
        print(f"⚠️ Lỗi tạo file âm thanh: {e}")

def play_alert_sound():
    """Phát âm thanh cảnh báo"""
    global alert_audio_file
    try:
        if alert_audio_file and os.path.exists(alert_audio_file):
            pygame.mixer.music.load(alert_audio_file)
            pygame.mixer.music.play()
    except Exception as e:
        print(f"⚠️ Lỗi phát âm thanh: {e}")


class DrowsinessDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Phát Hiện Buồn Ngủ")
        self.root.geometry("1200x700")
        self.root.configure(bg="#2C3E50")
        
        # Biến quản lý
        self.is_running = False
        self.cap = None
        self.model = None
        
        # Tạo file âm thanh cảnh báo
        create_alert_audio()
        
        # Layout chính
        main_frame = tk.Frame(root, bg="#2C3E50")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # === PHẦN BÊN TRÁI: ĐIỀU KHIỂN ===
        left_frame = tk.Frame(main_frame, bg="#34495E", width=300)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        # Tiêu đề
        title = tk.Label(
            left_frame, 
            text="🚗 Phát Hiện\nBuồn Ngủ",
            font=("Arial", 18, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            justify=tk.CENTER
        )
        title.pack(pady=20)
        
        # Các nút điều khiển
        btn_frame = tk.Frame(left_frame, bg="#34495E")
        btn_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Button(btn_frame, text="📹 Webcam", font=("Arial", 12, "bold"),
                 bg="#3498DB", fg="white", command=self.detect_webcam,
                 cursor="hand2", height=2).pack(fill=tk.X, pady=5)
        
        tk.Button(btn_frame, text="🎥 Video", font=("Arial", 12, "bold"),
                 bg="#E74C3C", fg="white", command=self.detect_video,
                 cursor="hand2", height=2).pack(fill=tk.X, pady=5)
        
        tk.Button(btn_frame, text="🖼️ Hình Ảnh", font=("Arial", 12, "bold"),
                 bg="#2ECC71", fg="white", command=self.detect_image,
                 cursor="hand2", height=2).pack(fill=tk.X, pady=5)
        
        tk.Button(btn_frame, text="⏹️ Dừng", font=("Arial", 12, "bold"),
                 bg="#95A5A6", fg="white", command=self.stop_detection,
                 cursor="hand2", height=2).pack(fill=tk.X, pady=5)
        
        # === PHẦN LỊCH SỬ ===
        history_label = tk.Label(
            left_frame,
            text="📋 Lịch Sử Cảnh Báo",
            font=("Arial", 14, "bold"),
            bg="#34495E",
            fg="#ECF0F1"
        )
        history_label.pack(pady=(20, 10))
        
        self.history_text = scrolledtext.ScrolledText(
            left_frame,
            width=35,
            height=20,
            font=("Courier", 9),
            bg="#2C3E50",
            fg="#ECF0F1",
            wrap=tk.WORD
        )
        self.history_text.pack(padx=20, pady=(0, 20), fill=tk.BOTH, expand=True)
        
        # === PHẦN BÊN PHẢI: HIỂN THỊ VIDEO ===
        right_frame = tk.Frame(main_frame, bg="#2C3E50")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Label hiển thị video
        self.video_label = tk.Label(right_frame, bg="black")
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Thông tin trạng thái
        self.status_label = tk.Label(
            right_frame,
            text="⏸️ Chờ nguồn video...",
            font=("Arial", 12),
            bg="#2C3E50",
            fg="#ECF0F1"
        )
        self.status_label.pack(pady=10)
    
    def add_history(self, message):
        """Thêm lịch sử cảnh báo"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.history_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.history_text.see(tk.END)
    
    def detect_webcam(self):
        """Nhận diện từ webcam"""
        if not self.is_running:
            threading.Thread(target=lambda: self.run_detection(0), daemon=True).start()
    
    def detect_video(self):
        """Nhận diện từ file video"""
        video_path = filedialog.askopenfilename(
            title="Chọn file video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if video_path and not self.is_running:
            threading.Thread(target=lambda: self.run_detection(video_path), daemon=True).start()
    
    def detect_image(self):
        """Nhận diện từ hình ảnh"""
        image_path = filedialog.askopenfilename(
            title="Chọn hình ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if image_path and not self.is_running:
            self.run_detection(image_path)
    
    def stop_detection(self):
        """Dừng nhận diện"""
        self.is_running = False
        self.status_label.config(text="⏸️ Đã dừng")
        self.add_history("⏹️ Dừng nhận diện")
    
    def run_detection(self, video_source):
        """Chạy nhận diện với hiển thị trên GUI"""
        self.is_running = True
        
        # Nạp mô hình
        if self.model is None:
            self.status_label.config(text="⏳ Đang tải mô hình...")
            self.model = YOLO("./runs/detect/driver_drowsiness_cpu/weights/best.pt")
            self.add_history("✅ Đã tải mô hình")
        
        # Kiểm tra nếu là ảnh
        is_image = False
        if isinstance(video_source, str):
            import os
            ext = os.path.splitext(video_source)[1].lower()
            is_image = ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        
        # Xử lý ảnh
        if is_image:
            self.status_label.config(text="📷 Đang nhận diện ảnh...")
            frame = cv2.imread(video_source)
            if frame is not None:
                results = self.model.predict(source=frame, conf=0.5, device=0, verbose=False)
                
                # Kiểm tra trạng thái
                drowsy_detected = False
                for r in results:
                    for box in r.boxes:
                        label = self.model.names[int(box.cls[0])]
                        if label in ["Eyes_closed", "Yawning"]:
                            drowsy_detected = True
                            break
                
                status = "BUỒN NGỦ" if drowsy_detected else "BÌNH THƯỜNG"
                frame = self.process_frame(frame, results, status)
                self.display_frame(frame)
                
                # Ghi lịch sử
                if drowsy_detected:
                    self.add_history("⚠️ Ảnh: BUỒN NGỦ")
                else:
                    self.add_history("✅ Ảnh: BÌNH THƯỜNG")
            self.is_running = False
            return
        
        # Xử lý video/webcam
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            self.status_label.config(text="❌ Không mở được video")
            self.is_running = False
            return
        
        source_name = "Webcam" if video_source == 0 else "Video"
        self.status_label.config(text=f"▶️ Đang chạy: {source_name}")
        self.add_history(f"▶️ Bắt đầu: {source_name}")
        
        last_alert_time = 0
        alert_cooldown = 3.0
        last_status = None  # Theo dõi trạng thái trước đó
        
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            results = self.model.predict(source=frame, conf=0.6, device=0, verbose=False, max_det=10)
            
            # Kiểm tra buồn ngủ
            drowsy_detected = False
            for r in results:
                for box in r.boxes:
                    label = self.model.names[int(box.cls[0])]
                    if label in ["Eyes_closed", "Yawning"]:
                        drowsy_detected = True
                        break
            
            # Xác định trạng thái hiện tại
            current_status = "BUỒN NGỦ" if drowsy_detected else "BÌNH THƯỜNG"
            
            # Ghi lịch sử khi trạng thái thay đổi
            current_time = time.time()
            if current_status != last_status and (current_time - last_alert_time) > alert_cooldown:
                if drowsy_detected:
                    self.add_history("⚠️ Trạng thái: BUỒN NGỦ")
                    # Phát âm thanh cảnh báo
                    threading.Thread(target=play_alert_sound, daemon=True).start()
                else:
                    self.add_history("✅ Trạng thái: BÌNH THƯỜNG")
                last_status = current_status
                last_alert_time = current_time
            
            # Vẽ và hiển thị
            frame = self.process_frame(frame, results, current_status)
            self.display_frame(frame)
            
            time.sleep(0.03)  # ~30 FPS
        
        self.cap.release()
        self.is_running = False
        self.status_label.config(text="⏸️ Đã dừng")
    
    def process_frame(self, frame, results, status="BÌNH THƯỜNG"):
        """Vẽ kết quả lên frame"""
        # Vẽ bounding box
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.model.names[cls]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                color = (0, 255, 0) if label == "Normal_face" else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Vẽ trạng thái tổng thể
        if status == "BUỒN NGỦ":
            status_color = (0, 0, 255)  # Đỏ
            status_bg = (0, 0, 128)  # Nền đỏ đậm
            status_text = "TRANG THAI: BUON NGU"
        else:
            status_color = (0, 255, 0)  # Xanh
            status_bg = (0, 128, 0)  # Nền xanh đậm
            status_text = "TRANG THAI: BINH THUONG"
        
        # Vẽ nền cho text
        (text_width, text_height), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (10, 10), (text_width + 30, text_height + 30), status_bg, -1)
        cv2.putText(frame, status_text, (20, text_height + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        return frame
    
    def display_frame(self, frame):
        """Hiển thị frame lên GUI"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize để vừa khung hiển thị
        h, w = frame_rgb.shape[:2]
        max_h, max_w = 600, 850
        scale = min(max_w/w, max_h/h)
        new_w, new_h = int(w*scale), int(h*scale)
        
        frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
        img = Image.fromarray(frame_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)


def main():
    root = tk.Tk()
    app = DrowsinessDetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
    
  
