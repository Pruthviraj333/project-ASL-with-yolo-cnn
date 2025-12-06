# cnn_train.py
import os, json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt

# ========== USER CONFIG ==========
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 8
MODEL_SAVE = os.path.join(os.path.dirname(__file__), '..', 'models', 'asl_cnn.h5')
CLASS_INDICES_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'class_indices.json')
# =================================

def build_model(input_shape=(64,64,3), num_classes=26):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def main():
    if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
        raise SystemExit('Please prepare dataset/train and dataset/val folders with class subfolders')

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    val_gen = val_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )

    num_classes = len(train_gen.class_indices)
    print('Classes:', train_gen.class_indices)

    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=num_classes)
    model.summary()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        verbose=1
    )

    model.save(MODEL_SAVE)
    print('Saved model to', MODEL_SAVE)

    # save class indices
    ci = {k:v for k,v in train_gen.class_indices.items()}
    with open(CLASS_INDICES_PATH, 'w') as f:
        json.dump(ci, f)
    print('Saved class indices to', CLASS_INDICES_PATH)

    # Plot training curves
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.legend(); plt.title('Accuracy')
    out = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'training_curves.png')
    plt.savefig(out)
    print('Saved training_curves.png to', out)

if __name__ == '__main__':
    main()
