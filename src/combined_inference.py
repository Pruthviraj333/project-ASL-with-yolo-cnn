# src/combined_inference.py
import cv2
import time
import json
import os
import numpy as np
from tensorflow.keras.models import load_model

# Try to import YOLO from ultralytics if available
USE_YOLO = False
YOLO_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'yolov8-hand.pt')

try:
    from ultralytics import YOLO
    if os.path.exists(YOLO_MODEL_PATH):
        print("Loading YOLO hand model from:", YOLO_MODEL_PATH)
        yolo = YOLO(YOLO_MODEL_PATH)
        USE_YOLO = True
    else:
        print("YOLO hand model not found at", YOLO_MODEL_PATH, "; falling back to center ROI.")
except Exception as e:
    print("ultralytics YOLO import failed or YOLO not used. Falling back to center ROI.", str(e))
    USE_YOLO = False

# Load CNN classifier model
ROOT = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH = os.path.join(ROOT, 'models', 'asl_cnn.h5')
IDX_PATH = os.path.join(ROOT, 'models', 'class_indices.json')

if not os.path.exists(MODEL_PATH) or not os.path.exists(IDX_PATH):
    raise FileNotFoundError("Model or class indices missing. Make sure models/asl_cnn.h5 and models/class_indices.json exist.")

model = load_model(MODEL_PATH)
with open(IDX_PATH, 'r') as f:
    class_idx = json.load(f)
inv_class = {int(v): k for k, v in class_idx.items()}

IMG_SIZE = (64, 64)  # same as training
SMOOTH_WINDOW = 7    # smoothing predictions (it was 5 before)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Check camera index or permission.")

prev_preds = []
fps_display = 0
prev_time = time.time()

print("Starting webcam. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame capture failed, exiting.")
        break

    h, w = frame.shape[:2]

    # detection path
    hand_crop = None
    bbox = None

    if USE_YOLO:
        # ultralytics returns results list; we use the first result
        results = yolo(frame, device='cpu', conf=0.3, verbose=False)
        # results is a list-like; handle gracefully
        try:
            r = results[0]
            boxes = r.boxes  # Boxes object
            if len(boxes) > 0:
                # use the highest confidence box (first)
                box = boxes[0]
                # get xyxy ints
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                # clip coordinates
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                bbox = (x1, y1, x2, y2)
                hand_crop = frame[y1:y2, x1:x2].copy()
            else:
                # no detection -> fallback to center ROI
                bbox = None
        except Exception as e:
            # any error from yolov5/ultralytics handling
            print("YOLO result handling error, falling back to center ROI:", e)
            bbox = None

    if hand_crop is None:
        # center ROI fallback
        side = min(h, w) // 2
        x1 = w // 2 - side // 2
        y1 = h // 2 - side // 2
        x2 = x1 + side
        y2 = y1 + side
        bbox = (x1, y1, x2, y2)
        hand_crop = frame[y1:y2, x1:x2].copy()

    # preprocess crop for CNN
    try:
        crop = cv2.resize(hand_crop, IMG_SIZE)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) / 255.0
        inp = np.expand_dims(crop_rgb, 0).astype(np.float32)
        probs = model.predict(inp, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = inv_class[pred_idx]
        pred_prob = float(probs[pred_idx])
    except Exception as e:
        pred_label = None
        pred_prob = 0.0
        print("Prediction error:", e)

    # smoothing
    prev_preds.append(pred_label)
    if len(prev_preds) > SMOOTH_WINDOW:
        prev_preds.pop(0)
    # choose the most common in window
    try:
        from collections import Counter
        most_common = Counter(prev_preds).most_common(1)[0][0]
    except Exception:
        most_common = pred_label

    # draw bbox and overlay
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Put prediction text
    label_text = f"Pred: {most_common} ({pred_prob:.2f})"
    cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Compute & display FPS
    cur_time = time.time()
    fps = 1.0 / (cur_time - prev_time) if (cur_time - prev_time) > 0 else 0.0
    prev_time = cur_time
    fps_display = 0.9 * fps_display + 0.1 * fps if fps_display else fps
    cv2.putText(frame, f"FPS: {fps_display:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("ASL Live", frame)

    # optional: show the crop in small window (helpful for debugging)
    try:
        small = cv2.resize(crop, (160, 160))
        cv2.imshow("Crop", small)
    except Exception:
        pass

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Exited.")
