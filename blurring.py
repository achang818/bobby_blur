import cv2
import numpy as np
from ultralytics import YOLO
from insightface.app import FaceAnalysis
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import threading
import queue
import os
import time
import urllib.request

# ==========================================
# 1. SETUP: InsightFace (Optimized)
# ==========================================
# We prefer CUDA (GPU). If you don't have a dedicated GPU, it falls back to CPU.
app = FaceAnalysis(name='buffalo_s', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Quick Hardware Check
import onnxruntime as ort
print(f"--- DEVICE CHECK: {ort.get_device()} | Providers: {ort.get_available_providers()} ---")

# ==========================================
# 2. SETUP: MediaPipe Hand Landmarker
# ==========================================
task_path = 'hand_landmarker.task'
if not os.path.exists(task_path):
    print("Downloading Model...")
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", task_path)

base_options = mp_python.BaseOptions(model_asset_path=task_path)
options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO, 
    num_hands=1, # Reduced to 1 hand to save power
    min_hand_detection_confidence=0.6
)

# ==========================================
# 3. IDENTITY AI WORKER
# ==========================================
class IdentityAI:
    def __init__(self, folder_path="targets"):
        self.folder_path = folder_path
        self.target_data = [] 
        self.results_cache = {}  
        self.task_queue = queue.Queue()
        self.pending_ids = set() 
        
        if not os.path.exists(self.folder_path):
            os.makedirs(self.folder_path)
            
        self.load_targets()
        threading.Thread(target=self._worker, daemon=True).start()

    def load_targets(self):
        self.target_data = []
        for filename in os.listdir(self.folder_path):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                img = cv2.imread(os.path.join(self.folder_path, filename))
                faces = app.get(img)
                if faces:
                    self.target_data.append((faces[0].normed_embedding, filename))
        print(f"Loaded {len(self.target_data)} targets.")

    def _worker(self):
        while True:
            track_id, head_roi = self.task_queue.get()
            if self.target_data:
                try:
                    faces = app.get(head_roi)
                    if faces:
                        current_emb = faces[0].normed_embedding
                        best_score, best_label = -1.0, "Unknown"
                        
                        for target_emb, filename in self.target_data:
                            sim = float(np.dot(target_emb, current_emb))
                            if sim > best_score:
                                best_score, best_label = sim, filename.split('.')[0]
                        
                        # CHANGED: 0.30 threshold for better matching on small models
                        self.results_cache[track_id] = (best_score > 0.45, best_score, best_label)
                except Exception as e:
                    print(f"AI Error: {e}")
            self.pending_ids.discard(track_id)
            self.task_queue.task_done()

    def add_to_queue(self, track_id, head_roi):
        if track_id not in self.pending_ids:
            self.pending_ids.add(track_id)
            self.task_queue.put((track_id, head_roi))

# ==========================================
# 4. MAIN SYSTEM (The Performance Loop)
# ==========================================
def live_system():
    model = YOLO('yolov8n.pt')
    ai = IdentityAI()
    cap = cv2.VideoCapture(0)
    
    # Optimization variables
    frame_count = 0
    process_every_n = 3 # Only run face/hands every 3rd frame
    last_timestamp_ms = 0

    with mp_vision.HandLandmarker.create_from_options(options) as hand_detector:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            
            # --- STEP 1: Fast YOLO Tracking (Every Frame) ---
            # We resize the input to YOLO to 640 for massive speed gains
            results = model.track(frame, persist=True, verbose=False, classes=[0], imgsz=640)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)

                    # --- STEP 2: Identity Logic (Skip Frames) ---
                    if frame_count % process_every_n == 0:
                        if track_id not in ai.results_cache or not ai.results_cache[track_id][0]:
                            head_roi = frame[max(0, y1-20):y1+int((y2-y1)*0.5), x1:x2].copy()
                            if head_roi.size > 0:
                                ai.add_to_queue(track_id, head_roi)

                    # Display cached results
                    if track_id in ai.results_cache:
                        is_match, score, label = ai.results_cache[track_id]
                        if is_match:
                            # Blur Match
                            roi = frame[y1:y2, x1:x2]
                            if roi.size > 0:
                                small = cv2.resize(roi, (10, 10))
                                frame[y1:y2, x1:x2] = cv2.resize(small, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST)
                            cv2.putText(frame, f"{label} ({score:.2f})", (x1, y1-10), 0, 0.7, (0,0,255), 2)
                        else:
                            cv2.putText(frame, f"Checking.. {score:.2f}", (x1, y1-10), 0, 0.5, (0,255,0), 1)

            # --- STEP 3: Hand Censoring (Skip Frames) ---
            if frame_count % process_every_n == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                ts = int(time.time() * 1000)
                if ts <= last_timestamp_ms: ts = last_timestamp_ms + 1
                last_timestamp_ms = ts
                
                hand_res = hand_detector.detect_for_video(mp_image, ts)
                if hand_res.hand_landmarks:
                    for lms in hand_res.hand_landmarks:
                        # Logic for middle finger up
                        if lms[12].y < lms[10].y and lms[8].y > lms[6].y:
                            h, w, _ = frame.shape
                            x_min = int(min([m.x for m in lms]) * w) - 20
                            y_min = int(min([m.y for m in lms]) * h) - 20
                            x_max = int(max([m.x for m in lms]) * w) + 20
                            y_max = int(max([m.y for m in lms]) * h) + 20
                            
                            hand_roi = frame[max(0, y_min):min(h, y_max), max(0, x_min):min(w, x_max)]
                            if hand_roi.size > 0:
                                frame[max(0, y_min):min(h, y_max), max(0, x_min):min(w, x_max)] = cv2.GaussianBlur(hand_roi, (51, 51), 0)

            cv2.imshow('Fast Multi-Target System', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('s') and results[0].boxes.id is not None:
                # Save new Target
                x1, y1, x2, y2 = map(int, results[0].boxes.xyxy[0])
                new_crop = frame[y1:y1+int((y2-y1)*0.6), x1:x2].copy()
                cv2.imwrite(f"targets/target_{int(time.time())}.jpg", new_crop)
                ai.load_targets()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    live_system()