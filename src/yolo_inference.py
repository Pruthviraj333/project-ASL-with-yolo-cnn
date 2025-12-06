# src/yolo_inference.py  (overwrite your existing file with this)
import os, time, sys
import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
YOLO_PATH = os.path.join(ROOT, 'models', 'yolov8-hand.pt')

print("Working dir:", os.getcwd())
print("Looking for YOLO weights at:", YOLO_PATH)

if not os.path.exists(YOLO_PATH):
    print("ERROR: YOLO weights not found at", YOLO_PATH)
    print("Put your yolov8-hand.pt in the models folder and rename it exactly to 'yolov8-hand.pt'")
    sys.exit(1)

try:
    from ultralytics import YOLO
except Exception as e:
    print("ERROR: failed to import ultralytics.YOLO:", e)
    print("Ensure ultralytics is installed in this venv: pip install ultralytics")
    sys.exit(1)

print("Loading YOLO model (this may take a few seconds)...")
try:
    model = YOLO(YOLO_PATH)
    print("YOLO model loaded successfully")
except Exception as e:
    print("ERROR: failed loading YOLO model:", e)
    sys.exit(1)

# Quick model summary (if available)
try:
    print("Model info:", model.model or "no model attribute available")
except Exception:
    pass

# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: cannot open webcam (index 0). Try another camera index or check permissions.")
    sys.exit(1)

print("Starting webcam. Press 'q' in window to quit.")
fps_last = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame capture failed - stopping")
        break

    # run detection (on frame)
    try:
        results = model(frame, conf=0.35, device='cpu')  # use CPU device
    except Exception as e:
        print("Error during model(frame):", e)
        break

    # results is list-like; draw boxes
    try:
        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                # b.xyxy gives tensor-like; convert to numpy if available
                try:
                    xyxy = b.xyxy[0].cpu().numpy().astype(int)
                except Exception:
                    # fallback if xyxy is simple list/array
                    xyxy = np.array(b.xyxy[0]).astype(int)
                x1, y1, x2, y2 = xyxy
                conf = float(b.conf[0]) if hasattr(b, 'conf') else 0.0
                cls = int(b.cls[0]) if hasattr(b, 'cls') else 0
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"hand {conf:.2f}", (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        else:
            # optional: draw center ROI if nothing detected (visual feedback)
            h,w = frame.shape[:2]
            side = min(h,w) * 2 // 3
            x1 = w//2 - side//2; y1 = h//2 - side//2
            x2 = x1+side; y2 = y1+side
            cv2.rectangle(frame, (x1,y1),(x2,y2), (255,0,0), 2)
            cv2.putText(frame, "No hand detected (center ROI shown)", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    except Exception as e:
        print("Error drawing boxes:", e)

    # FPS display
    now = time.time()
    fps = 1.0 / (now - fps_last) if (now - fps_last) > 0 else 0.0
    fps_last = now
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("YOLO Hand Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quit pressed")
        break

cap.release()
cv2.destroyAllWindows()
print("Exited cleanly.")
