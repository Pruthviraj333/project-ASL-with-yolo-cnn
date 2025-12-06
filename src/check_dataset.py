# src/check_dataset.py
import os

for s in ['train', 'val', 'test']:
    path = os.path.join('dataset', s)
    print("Split:", s)
    if not os.path.exists(path):
        print("  (missing)", path)
        continue
    for cls in sorted(os.listdir(path)):
        p = os.path.join(path, cls)
        if os.path.isdir(p):
            count = len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
            print(" ", cls, count)
