# evaluate_cnn.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'asl_cnn.h5')
TEST_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'test')
IMG_SIZE = (64,64)
BATCH_SIZE = 32

model = load_model(MODEL_PATH)
test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)
steps = test_gen.samples // BATCH_SIZE + 1
preds = model.predict(test_gen, steps=steps, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes
labels = list(test_gen.class_indices.keys())

print(classification_report(y_true, y_pred, target_names=labels))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel('Predicted'); plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), '..', 'outputs', 'confusion_matrix.png'))
print('Saved confusion_matrix.png')
