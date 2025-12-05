# 🗑️ ML Model - Garbage Segregation

A deep learning binary classifier that distinguishes between **genuine garbage** and **not garbage** using transfer learning with MobileNetV2.

## 🎯 Features

- **Binary Classification**: `genuine_garbage` vs `not_garbage`
- **Transfer Learning**: MobileNetV2 pretrained on ImageNet
- **Multiple Datasets**: TACO (Zenodo) + CIFAR-10
- **TFLite Export**: Optimized model for mobile/edge deployment
- **Data Augmentation**: Rotation, flip, zoom, shift for robust training

## 📊 Datasets Used

| Dataset | Source | Purpose |
|---------|--------|---------|
| **TACO** | [Zenodo](https://zenodo.org/records/3354286) | Real-world litter/garbage images |
| **CIFAR-10** | TensorFlow/Keras | Not-garbage samples |

## 🏗️ Model Architecture

```
MobileNetV2 (pretrained, frozen) 
    → GlobalAveragePooling2D 
    → BatchNormalization 
    → Dropout(0.5) 
    → Dense(256, ReLU) 
    → BatchNormalization 
    → Dropout(0.3) 
    → Dense(2, Softmax)
```

- **Input Size**: 224×224×3
- **Output**: 2 classes (genuine_garbage, not_garbage)
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy

## 🚀 Quick Start

### Local Training

```bash
# Install dependencies
pip install tensorflow pillow matplotlib seaborn scikit-learn tqdm

# Run training
python train_local.py
```

### Google Colab

1. Upload `Garbage_Classification_Colab.ipynb` to Google Colab
2. Enable GPU runtime (Runtime → Change runtime type → GPU)
3. Upload your `kaggle.json` when prompted
4. Run all cells

## 📁 Project Structure

```
garbage_classifier/
├── train_local.py                    # Local training script
├── Garbage_Classification_Colab.ipynb # Colab notebook
├── datasets/                         # Downloaded datasets
│   ├── taco/                         # TACO dataset
│   └── cifar_not_garbage/            # CIFAR-10 images
├── dataset/                          # Processed train/val split
│   ├── train/
│   │   ├── genuine_garbage/
│   │   └── not_garbage/
│   └── val/
│       ├── genuine_garbage/
│       └── not_garbage/
├── garbage_classifier_savedmodel/    # TensorFlow SavedModel
├── garbage_classifier.tflite         # TFLite model
├── training_plots.png                # Training curves
└── confusion_matrix.png              # Evaluation metrics
```

## 📈 Training Features

- **EarlyStopping**: Prevents overfitting (patience=5)
- **ModelCheckpoint**: Saves best model
- **Fine-tuning**: Unfreezes last 30 layers after initial training
- **Data Augmentation**: 
  - Rotation: ±30°
  - Width/Height Shift: 20%
  - Shear/Zoom: 20%
  - Horizontal Flip

## 🔧 Inference

### Python (Keras)

```python
from PIL import Image
import numpy as np
from tensorflow import keras

model = keras.models.load_model('garbage_classifier_savedmodel')

img = Image.open('test_image.jpg').convert('RGB').resize((224, 224))
img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

prediction = model.predict(img_array)
class_names = ['genuine_garbage', 'not_garbage']
result = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print(f"Prediction: {result} ({confidence:.1f}%)")
```

### TFLite (Mobile/Edge)

```python
import tensorflow as tf
from PIL import Image
import numpy as np

interpreter = tf.lite.Interpreter(model_path='garbage_classifier.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

img = np.array(Image.open('test.jpg').resize((224, 224)), dtype=np.float32) / 255.0
img = np.expand_dims(img, axis=0)

interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()

prediction = interpreter.get_tensor(output_details[0]['index'])[0]
```

## 📋 Requirements

- Python 3.8+
- TensorFlow 2.x
- Pillow
- Matplotlib
- Seaborn
- Scikit-learn
- tqdm

## 📄 License

MIT License

## 🙏 Acknowledgments

- [TACO Dataset](http://tacodataset.org/) - Trash Annotations in Context
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) - Canadian Institute For Advanced Research
- [MobileNetV2](https://arxiv.org/abs/1801.04381) - Google Research
