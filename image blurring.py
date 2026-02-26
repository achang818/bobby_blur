import cv2
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import threading
import queue
import os
import time

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

class GenderAI:
    def __init__(self):
        self.results_cache = {}  
        self.task_queue = queue.Queue()
        self.pending_ids = set()
        
        print("--- INITIALIZING AI MODELS ---")
        # Warm up
        try:
            DeepFace.analyze(np.zeros((224, 224, 3), dtype=np.uint8), 
                             actions=['gender', 'race'], 
                             enforce_detection=False,
                             silent=True)
        except: pass
        
        threading.Thread(target=self._process_queue, daemon=True).start()

    def _process_queue(self):
        while True:
            track_id, roi = self.task_queue.get()
            try:
                # We use 'opencv' for speed, but 'retinaface' is more accurate if you have a GPU
                res = DeepFace.analyze(roi, 
                                     actions=['gender', 'race'], 
                                     enforce_detection=True, 
                                     detector_backend='opencv', 
                                     silent=True)
                
                if res:
                    face_data = res[0]
                    g_scores = face_data['gender']
                    race = face_data['dominant_race']
                    
                    # Store everything for debugging
                    self.results_cache[track_id] = {
                        "gender": face_data['dominant_gender'],
                        "man_score": g_scores['Man'],
                        "woman_score": g_scores['Woman'],
                        "race": race,
                        "timestamp": time.time()
                    }
            except Exception as e:
                # If detection fails, we mark it so we can try again later
                pass
            finally:
                self.pending_ids.discard(track_id)
                self.task_queue.task_done()

    def add_task(self, track_id, roi):
        if track_id not in self.pending_ids:
            self.pending_ids.add(track_id)
            self.task_queue.put((track_id, roi))

def live_debug_system(target_gender='Man', target_race=None):
    model = YOLO('yolov8n.pt')
    ai = GenderAI()
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret: break

        results = model.track(frame, persist=True, verbose=False, classes=[0], imgsz=320)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                
                # Draw the Person Box (Green)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)

                # --- 1. ANALYSIS TRIGGER ---
                # If not in cache, or cache is older than 5 seconds, re-analyze
                needs_update = True
                if track_id in ai.results_cache:
                    if time.time() - ai.results_cache[track_id]['timestamp'] < 5:
                        needs_update = False

                if needs_update:
                    head_h = int((y2 - y1) * 0.4)
                    head_roi = frame[max(0, y1):max(0, y1+head_h), max(0, x1):max(0, x2)].copy()
                    
                    if head_roi.size > 0:
                        # Draw what the AI is "seeing" in Yellow for debug
                        cv2.rectangle(frame, (x1, y1), (x2, y1+head_h), (0, 255, 255), 2)
                        ai.add_task(track_id, head_roi)

                # --- 2. DEBUG DISPLAY & BLUR ---
                if track_id in ai.results_cache:
                    data = ai.results_cache[track_id]
                    
                    # Debug Text
                    info_text = f"ID:{track_id} {data['gender']} (M:{data['man_score']:.0f}% W:{data['woman_score']:.0f}%)"
                    race_text = f"Race: {data['race']}"
                    cv2.putText(frame, info_text, (x1, y1 - 25), 0, 0.5, (255, 255, 255), 1)
                    cv2.putText(frame, race_text, (x1, y1 - 10), 0, 0.5, (255, 255, 255), 1)

                    # BLUR LOGIC
                    # Check gender match AND race match
                    match_gender = data['gender'] == target_gender
                    match_race = (target_race is None or data['race'] == target_race)

                    if match_gender and match_race:
                        roi = frame[y1:y2, x1:x2]
                        if roi.size > 0:
                            # Strong Pixelation
                            h, w = roi.shape[:2]
                            temp = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
                            frame[y1:y2, x1:x2] = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
                            cv2.putText(frame, "TARGET MATCHED", (x1, y1 + 20), 0, 0.6, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "Analyzing...", (x1, y1 - 10), 0, 0.5, (0, 255, 255), 1)

        cv2.imshow('DEBUG MODE: Gender/Race Blur', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Start with target_race=None to see if it blurs at all first
    live_debug_system(target_gender='Man', target_race=None)