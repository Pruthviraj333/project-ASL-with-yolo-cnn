import os
import random
import shutil

ROOT = os.path.join(os.path.dirname(__file__), '..')
SRC_TRAIN = os.path.join(ROOT, 'dataset_raw', 'asl_alphabet_train')
SRC_TEST  = os.path.join(ROOT, 'dataset_raw', 'asl_alphabet_test')
DST = os.path.join(ROOT, 'dataset')

# folders to ignore
exclude_folders = {'space', 'nothing', 'del'}
exclude_letters = {'J', 'Z'}   # dynamic signs

train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

os.makedirs(DST, exist_ok=True)

print("Reading training folders from:", SRC_TRAIN)
folders = [f for f in sorted(os.listdir(SRC_TRAIN)) if os.path.isdir(os.path.join(SRC_TRAIN, f))]
print("Found class folders:", folders)

# ------------ SPLIT TRAIN FOLDERS ------------
for cls in folders:
    cls_upper = cls.upper()

    if cls in exclude_folders:
        print(f"Skipping non-letter folder: {cls}")
        continue

    if cls_upper in exclude_letters:
        print(f"Skipping dynamic letter (J/Z): {cls_upper}")
        continue

    src_cls = os.path.join(SRC_TRAIN, cls)
    imgs = [f for f in os.listdir(src_cls) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    if not imgs:
        print("No images in:", cls)
        continue

    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)

    train_files = imgs[:n_train]
    val_files = imgs[n_train:n_train + n_val]
    test_files = imgs[n_train + n_val:]

    for split_name, file_list in [('train', train_files), ('val', val_files), ('test', test_files)]:
        outdir = os.path.join(DST, split_name, cls_upper)
        os.makedirs(outdir, exist_ok=True)

        for fname in file_list:
            shutil.copy(os.path.join(src_cls, fname), os.path.join(outdir, fname))

    print(f"{cls_upper}: Train={len(train_files)} | Val={len(val_files)} | Test={len(test_files)}")

# ------------ ADD EXTRA TEST IMAGES ------------
print("\nAdding extra test images from:", SRC_TEST)

if os.path.exists(SRC_TEST):
    test_files = [f for f in os.listdir(SRC_TEST) if f.lower().endswith(('.jpg', '.png'))]

    for fname in test_files:
        # filename pattern = A_test_1.jpg or A_1.jpg or similar
        label = fname[0].upper()

        if label in exclude_letters:
            print("Skipping test for letter:", label)
            continue

        outdir = os.path.join(DST, 'test', label)
        os.makedirs(outdir, exist_ok=True)
        shutil.copy(os.path.join(SRC_TEST, fname), os.path.join(outdir, fname))

    print("Extra test images added:", len(test_files))

print("\nDataset prepared successfully!")
print("Output in dataset/train , dataset/val , dataset/test")
