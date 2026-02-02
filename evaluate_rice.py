import tensorflow as tf
import builtins
builtins.tf = tf
import os
import json

# Configuration
DATA_DIR = "data/riceleaf"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Chargement du modèle et des données de test...")

# Workaround for Keras 3 loading issue where 'quantization_config' is not recognized by Dense
from tensorflow.keras.layers import Dense
class PatchedDense(Dense):
    def __init__(self, *args, **kwargs):
        if 'quantization_config' in kwargs:
            kwargs.pop('quantization_config')
        super().__init__(*args, **kwargs)

model = tf.keras.models.load_model('best_rice_model.keras', safe_mode=False, custom_objects={'Dense': PatchedDense})

test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'test'),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

print("Évaluation en cours...")
test_loss, test_acc = model.evaluate(test_ds)

print(f"\nRésultats finaux sur le jeu de TEST :")
print(f"Loss: {test_loss:.4f}")
print(f"Accuracy: {test_acc:.4f}")
