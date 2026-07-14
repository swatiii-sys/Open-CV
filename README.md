# 🧑‍💻 Real-Time Face Recognition System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

A custom Deep Learning project by **Swati Chhanikar** that performs real-time facial recognition using Transfer Learning.

This system is trained to differentiate and recognize specific individuals (Swati and Vanshree) by combining the power of the `MobileNetV3Large` architecture with real-time face detection using OpenCV Haar Cascades.

## ✨ Features
- **Transfer Learning**: Utilizes a pre-trained `MobileNetV3Large` base model for robust feature extraction.
- **Custom Classification Head**: Features a custom fully connected dense network (`1024 -> Dropout -> 256 -> Dropout -> 64 -> 1`) optimized for binary classification (Sigmoid activation).
- **Data Augmentation**: Implements `RandomFlip`, `RandomRotation`, and `RandomZoom` via Keras Sequential layers to improve model generalization.
- **Real-Time Detection**: Uses `haarcascade_frontalface_default.xml` alongside OpenCV `VideoCapture` to draw bounding boxes and overlay predicted names on live webcam feeds.
- **Dataset Optimization**: Uses `image_dataset_from_directory` with `AUTOTUNE` caching and prefetching for efficient training pipelines.

## 🛠️ Prerequisites
Make sure you have the following installed:
- Python 3.8+
- TensorFlow 2.x
- OpenCV (`opencv-python`)
- Matplotlib
- NumPy

```bash
pip install tensorflow opencv-python matplotlib numpy
```

## 📁 Project Structure
The model expects a directory structure for the image dataset as follows:
```text
my_data/
├── swati/
│   ├── swati_c10.jpg
│   ├── swati_c12.jpg
│   └── ...
└── vanshree/
    ├── vanshree61.jpg
    └── ...
```
Ensure you have the Haar Cascade XML file (`haarcascade_frontalface_default.xml`) in your working directory for the live webcam script to function.

## 🚀 How It Works
1. **Data Loading**: Images are loaded and resized to `224x224` pixels.
2. **Preprocessing**: The dataset is split into 80% training and 20% validation. Augmentation layers are applied to prevent overfitting.
3. **Model Architecture**: 
    - Base: Frozen `MobileNetV3Large` (weights pre-trained on ImageNet).
    - Top: Dense classification layers outputting a single probability value.
4. **Training**: Compiled with Adam Optimizer (`learning_rate=0.0001`) and Binary Crossentropy loss. Trained for 50 epochs.
5. **Inference**: The OpenCV script captures webcam frames, detects face coordinates via Haar Cascade, crops/resizes the face, and feeds it into the Keras model to predict and display the name.

## 📊 Training Performance
The script includes Matplotlib visualizations that plot **Training vs. Validation Accuracy** and **Training vs. Validation Loss** over the 50 epochs to monitor model convergence.

## 💻 Running the Live Webcam Detection
Once the model is trained, the final cell in the notebook initializes the webcam. 
- A bounding box will appear around detected faces.
- The predicted class name will hover above the box.
<img width="1200" height="514" alt="open_cv" src="https://github.com/user-attachments/assets/dc5b16ea-152f-49cc-aa47-60434e465c04" />
- Press **`q`** to quit the video stream and close the window.
