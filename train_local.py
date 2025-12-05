"""
Garbage Classification Model - Local Training Script
Binary Classifier: genuine_garbage vs not_garbage
"""
import os
import sys
import zipfile
import random
import json
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
from glob import glob

# Check TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    print("Installing required packages...")
    os.system("pip install tensorflow pillow matplotlib seaborn scikit-learn tqdm")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam
    from sklearn.metrics import classification_report, confusion_matrix

# ==================== CONFIGURATION ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
UNIFIED_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(UNIFIED_DIR, "train")
VAL_DIR = os.path.join(UNIFIED_DIR, "val")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

print(f"TensorFlow: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ==================== DATASET DOWNLOAD ====================
def download_file(url, dest):
    """Download file with progress"""
    print(f"📥 Downloading: {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"✅ Saved to: {dest}")

def setup_datasets():
    """Download and prepare all datasets"""
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # 1. Download TACO from Zenodo
    print("\n" + "="*50)
    print("📥 DOWNLOADING TACO DATASET")
    print("Source: https://zenodo.org/records/3354286")
    print("="*50)
    
    taco_dir = os.path.join(DATASET_DIR, "taco")
    taco_zip = os.path.join(DATASET_DIR, "taco_data.zip")
    
    if not os.path.exists(taco_dir) or len(os.listdir(taco_dir)) == 0:
        os.makedirs(taco_dir, exist_ok=True)
        TACO_URL = "https://zenodo.org/records/3354286/files/TACO.zip?download=1"
        download_file(TACO_URL, taco_zip)
        
        print("📦 Extracting TACO...")
        with zipfile.ZipFile(taco_zip, 'r') as z:
            z.extractall(taco_dir)
        os.remove(taco_zip)
    else:
        print("✅ TACO already exists, skipping download")
    
    # 2. Load CIFAR-10 for NOT_GARBAGE
    print("\n" + "="*50)
    print("📥 LOADING CIFAR-10 (NOT_GARBAGE)")
    print("="*50)
    
    cifar_dir = os.path.join(DATASET_DIR, "cifar_not_garbage")
    if not os.path.exists(cifar_dir) or len(glob(f"{cifar_dir}/*.jpg")) < 100:
        os.makedirs(cifar_dir, exist_ok=True)
        (cifar_x, _), _ = keras.datasets.cifar10.load_data()
        
        indices = random.sample(range(len(cifar_x)), min(2000, len(cifar_x)))
        for i, idx in enumerate(tqdm(indices, desc="Saving CIFAR images")):
            img = Image.fromarray(cifar_x[idx]).resize(IMG_SIZE, Image.LANCZOS)
            img.save(os.path.join(cifar_dir, f"cifar_{i}.jpg"))
        print(f"✅ Saved {len(indices)} CIFAR-10 images")
    else:
        print("✅ CIFAR-10 images already exist")
    
    return taco_dir, cifar_dir

def prepare_unified_dataset(taco_dir, cifar_dir):
    """Merge datasets into train/val structure"""
    print("\n" + "="*50)
    print("🔄 PREPARING UNIFIED DATASET")
    print("="*50)
    
    # Create directories
    for split in ['train', 'val']:
        for cls in ['genuine_garbage', 'not_garbage']:
            os.makedirs(os.path.join(UNIFIED_DIR, split, cls), exist_ok=True)
    
    # Collect garbage images from TACO
    garbage_files = []
    for pattern in [f"{taco_dir}/**/*.jpg", f"{taco_dir}/**/*.JPG", f"{taco_dir}/**/*.png"]:
        garbage_files.extend(glob(pattern, recursive=True))
    random.shuffle(garbage_files)
    print(f"Found {len(garbage_files)} garbage images from TACO")
    
    # NOT_GARBAGE files from CIFAR
    not_garbage_files = glob(f"{cifar_dir}/*.jpg")
    random.shuffle(not_garbage_files)
    print(f"Found {len(not_garbage_files)} not_garbage images from CIFAR-10")
    
    # Balance dataset
    n = min(len(garbage_files), len(not_garbage_files), 2000)  # Limit for faster training
    garbage_files = garbage_files[:n]
    not_garbage_files = not_garbage_files[:n]
    split_idx = int(0.8 * n)
    
    def save_images(files, dest_dir, prefix):
        for i, f in enumerate(tqdm(files, desc=f"Processing {prefix}")):
            try:
                img = Image.open(f).convert('RGB').resize(IMG_SIZE, Image.LANCZOS)
                img.save(os.path.join(dest_dir, f"{prefix}_{i}.jpg"))
            except Exception as e:
                continue
    
    # Process and save
    save_images(garbage_files[:split_idx], os.path.join(TRAIN_DIR, "genuine_garbage"), "garbage")
    save_images(garbage_files[split_idx:], os.path.join(VAL_DIR, "genuine_garbage"), "garbage")
    save_images(not_garbage_files[:split_idx], os.path.join(TRAIN_DIR, "not_garbage"), "notgarbage")
    save_images(not_garbage_files[split_idx:], os.path.join(VAL_DIR, "not_garbage"), "notgarbage")
    
    train_garbage = len(os.listdir(os.path.join(TRAIN_DIR, "genuine_garbage")))
    train_not = len(os.listdir(os.path.join(TRAIN_DIR, "not_garbage")))
    val_garbage = len(os.listdir(os.path.join(VAL_DIR, "genuine_garbage")))
    val_not = len(os.listdir(os.path.join(VAL_DIR, "not_garbage")))
    
    print(f"\n✅ Dataset prepared!")
    print(f"   Train: {train_garbage} garbage, {train_not} not_garbage")
    print(f"   Val: {val_garbage} garbage, {val_not} not_garbage")

def create_data_generators():
    """Create train and validation data generators"""
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    val_gen = val_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )
    
    return train_gen, val_gen

def build_model():
    """Build MobileNetV2 transfer learning model"""
    print("\n" + "="*50)
    print("🏗️ BUILDING MODEL")
    print("="*50)
    
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')]
    )
    
    model.summary()
    return model, base_model

def train_model(model, train_gen, val_gen):
    """Train the model"""
    print("\n" + "="*50)
    print("🚀 TRAINING MODEL")
    print("="*50)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(os.path.join(BASE_DIR, 'best_model.keras'), monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def fine_tune_model(model, base_model, train_gen, val_gen):
    """Fine-tune the model"""
    print("\n" + "="*50)
    print("🔧 FINE-TUNING MODEL")
    print("="*50)
    
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(name='precision'), keras.metrics.Recall(name='recall')]
    )
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(os.path.join(BASE_DIR, 'best_model_finetuned.keras'), monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    
    history = model.fit(train_gen, epochs=5, validation_data=val_gen, callbacks=callbacks, verbose=1)
    return history

def evaluate_model(model, val_gen, history, class_names):
    """Evaluate and visualize results"""
    print("\n" + "="*50)
    print("📊 EVALUATION")
    print("="*50)
    
    # Training plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Val')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Val')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'training_plots.png'), dpi=150)
    plt.show()
    
    # Confusion matrix
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'confusion_matrix.png'), dpi=150)
    plt.show()
    
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_true, y_pred, target_names=class_names))

def export_model(model):
    """Export model to SavedModel and TFLite"""
    print("\n" + "="*50)
    print("💾 EXPORTING MODEL")
    print("="*50)
    
    # SavedModel
    saved_model_path = os.path.join(BASE_DIR, 'garbage_classifier_savedmodel')
    model.save(saved_model_path)
    print(f"✅ SavedModel: {saved_model_path}")
    
    # TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(BASE_DIR, 'garbage_classifier.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = os.path.getsize(tflite_path) / 1024 / 1024
    print(f"✅ TFLite: {tflite_path} ({size_mb:.2f} MB)")
    
    return tflite_path

def main():
    print("\n" + "="*60)
    print("🗑️ GARBAGE CLASSIFICATION MODEL TRAINING")
    print("="*60)
    
    # Step 1: Download datasets
    taco_dir, cifar_dir = setup_datasets()
    
    # Step 2: Prepare unified dataset
    prepare_unified_dataset(taco_dir, cifar_dir)
    
    # Step 3: Create data generators
    train_gen, val_gen = create_data_generators()
    class_names = list(train_gen.class_indices.keys())
    print(f"Classes: {class_names}")
    
    # Step 4: Build model
    model, base_model = build_model()
    
    # Step 5: Train
    history = train_model(model, train_gen, val_gen)
    
    # Step 6: Fine-tune
    history_ft = fine_tune_model(model, base_model, train_gen, val_gen)
    
    # Step 7: Evaluate
    evaluate_model(model, val_gen, history, class_names)
    
    # Step 8: Export
    tflite_path = export_model(model)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"📁 Models saved to: {BASE_DIR}")
    print(f"   - garbage_classifier.tflite")
    print(f"   - garbage_classifier_savedmodel/")
    print(f"   - training_plots.png")
    print(f"   - confusion_matrix.png")

if __name__ == "__main__":
    main()
