"""
cctv_guardian_demo.py

Demo: Video -> YOLOv8 detection -> simple centroid tracker -> activity scoring ->
live wave graph -> alert when threshold exceeded.

Run:
    python cctv_guardian_demo.py --source 0         # webcam
    python cctv_guardian_demo.py --source video.mp4 # sample file
"""

import cv2
import time
import argparse
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from ultralytics import YOLO
import threading

# Optional alert sound
try:
    from playsound import playsound
except Exception:
    playsound = None

# ---------- PARAMETERS ----------
MODEL_NAME = "yolov8n.pt"   # lightweight; good for CPU
CONF_THRESHOLD = 0.35       # minimum detection confidence
MATCH_DIST = 60             # px; max distance to match detection to existing track
LOITER_SECONDS = 20         # seconds to consider a person loitering
LOITER_MOVE_TOLERANCE = 5   # px considered "stationary"
RUN_SPEED_THRESHOLD = 80.0  # px per second considered running (tune per resolution)

# Scoring weights (walking gives 0 score now ✅)
SCORE_WEIGHTS = {
    "per_person": 0,
    "loiter": 3,
    "run": 5
}

# ✅ Threshold lowered to 20
SCORE_THRESHOLD = 20

GRAPH_WINDOW_SECONDS = 120  # graph time window
ALERT_COOLDOWN = 6         # seconds between repeated alerts
# --------------------------------

# A simple centroid-based tracker
class SimpleTracker:
    def __init__(self, max_distance=MATCH_DIST):
        self.tracks = {}
        self.next_id = 0
        self.max_distance = max_distance

    def _centroid(self, box):
        x1,y1,x2,y2 = box
        return ((x1+x2)//2, (y1+y2)//2)

    def update(self, detections, timestamp):
        centroids = [self._centroid(b) for b in detections]
        assigned_detections = set()

        for tid, t in list(self.tracks.items()):
            best_i, best_dist = None, 1e9
            for i, c in enumerate(centroids):
                if i in assigned_detections:
                    continue
                dist = np.linalg.norm(np.array(c) - np.array(t['centroid']))
                if dist < best_dist:
                    best_dist, best_i = dist, i
            if best_i is not None and best_dist < self.max_distance:
                newc = centroids[best_i]
                dt = max(1e-3, timestamp - t['last_seen'])
                move = np.linalg.norm(np.array(newc) - np.array(t['centroid']))
                speed = (move / dt) if dt > 0 else 0.0
                t['centroid'] = newc
                t['last_seen'] = timestamp
                t['speed'] = speed

                if move <= LOITER_MOVE_TOLERANCE:
                    if t['stationary_start'] is None:
                        t['stationary_start'] = timestamp
                    t['stationary_time'] = timestamp - t['stationary_start']
                else:
                    t['stationary_start'] = None
                    t['stationary_time'] = 0.0

                assigned_detections.add(best_i)

        for i, c in enumerate(centroids):
            if i in assigned_detections:
                continue
            self.tracks[self.next_id] = {
                "centroid": c,
                "last_seen": timestamp,
                "speed": 0.0,
                "stationary_start": None,
                "stationary_time": 0.0
            }
            self.next_id += 1

        stale = []
        for tid, t in self.tracks.items():
            if timestamp - t['last_seen'] > 2.0:
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return self.tracks

def compute_activity_score(tracks):
    score = 0
    for t in tracks.values():
        if t.get('stationary_time', 0) >= LOITER_SECONDS:
            score += SCORE_WEIGHTS['loiter']
        if t.get('speed', 0) >= RUN_SPEED_THRESHOLD:
            score += SCORE_WEIGHTS['run']
    return score

def draw_info_on_frame(frame, boxes, tracks, score, threshold):
    for (x1,y1,x2,y2,conf) in boxes:
        cv2.rectangle(frame, (x1,y1), (x2,y2), (20,200,20), 2)
        cv2.putText(frame, f"P {conf:.2f}", (x1, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

    for tid, t in tracks.items():
        cx, cy = int(t['centroid'][0]), int(t['centroid'][1])
        cv2.circle(frame, (cx,cy), 4, (0,0,255), -1)
        txt = f"ID:{tid} s:{int(t.get('stationary_time',0))} sp:{int(t.get('speed',0))}"
        cv2.putText(frame, txt, (cx+6, cy-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,200,0), 1)

    # Always show current score
    cv2.putText(frame, f"Score: {score}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0,0,255) if score>threshold else (0,200,0), 2)

    # 🚨 Big alert overlay
    if score > threshold:
        h, w = frame.shape[:2]
        cv2.putText(frame, "!!! ALERT !!!", (w//4, h//2),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,0,255), 5, cv2.LINE_AA)
        cv2.putText(frame, "Suspicious Activity Detected", (w//6, h//2 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3, cv2.LINE_AA)

    return frame

def alert_action():
    print("!!! ALERT: Suspicious activity detected !!!")
    try:
        if playsound:
            threading.Thread(target=playsound, args=("alert.mp3",), daemon=True).start()
    except Exception as e:
        print("Could not play sound:", e)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0",
                        help="Video source: 0 for webcam, or path to video file, or rtsp://...")
    return parser.parse_args()

def main():
    args = parse_args()
    source = args.source
    if source == "0":
        source = 0

    print("Loading YOLO model...")
    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("ERROR: Cannot open video source:", source)
        return

    tracker = SimpleTracker()
    scores_deque = deque(maxlen=GRAPH_WINDOW_SECONDS)
    timestamps = deque(maxlen=GRAPH_WINDOW_SECONDS)
    last_alert_time = 0

    plt.ion()
    fig, ax = plt.subplots(figsize=(8,3))
    ax.set_title("Activity Score (live)")
    ax.set_ylim(0, max(10, SCORE_THRESHOLD*2))
    ax.set_xlim(0, GRAPH_WINDOW_SECONDS)
    line, = ax.plot([], [], '-b')
    ax.axhline(y=SCORE_THRESHOLD, color='r', linestyle='--', label='Threshold')
    ax.legend(loc='upper right')
    plt.show(block=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or cannot read frame.")
            break

        now = time.time()
        results = model(frame)[0]

        boxes = []
        for box in results.boxes:
            try:
                xy = box.xyxy[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
            except Exception:
                continue
            x1,y1,x2,y2 = map(int, xy)
            if cls == 0 and conf >= CONF_THRESHOLD:
                boxes.append((x1,y1,x2,y2, conf))

        detection_boxes_only = [(x1,y1,x2,y2) for (x1,y1,x2,y2,_) in boxes]
        tracks = tracker.update(detection_boxes_only, now)

        score = compute_activity_score(tracks)

        scores_deque.append(score)
        timestamps.append(now)

        ys = list(scores_deque)
        xs = list(range(len(ys)))
        line.set_data(xs, ys)
        ax.set_xlim(0, max(GRAPH_WINDOW_SECONDS, len(ys)))
        ax.set_ylim(0, max(10, max(ys) + 5))
        fig.canvas.draw()
        fig.canvas.flush_events()

        vis_frame = draw_info_on_frame(frame.copy(), boxes, tracks, score, SCORE_THRESHOLD)
        cv2.imshow("CCTV Guardian - Press q to quit", vis_frame)

        if score > SCORE_THRESHOLD and (now - last_alert_time) > ALERT_COOLDOWN:
            alert_action()
            last_alert_time = now

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
