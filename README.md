# Traffic-Sign-Recognition (Custom CNN from Scratch)
Image Processing &amp; Computer Vision Project (2025-2-Eng) - Team 12. Traffic Sign Recognition using classical CV techniques on the GTSRB dataset.

## 1. Project Overview
This project implements a complete end-to-end Computer Vision pipeline for classifying German Traffic Signs (GTSRB). Per project guidelines, a Custom Convolutional Neural Network (CNN) was built entirely from scratch utilizing `CuPy` for GPU acceleration, avoiding high-level deep learning frameworks like PyTorch or Keras.

![The app names a stop sign](docs/screenshots/new-app.png)

### Demo video



https://github.com/user-attachments/assets/151bc9c6-12df-446e-a120-3d585a11272f



[Watch the demo](docs/demo.mp4) (35 seconds, computer voice and captions).

### Team

Mohamed Ahmed, Fady Mahrous and Ahmed Abdelaziz.

### What was done
1.  **Preprocessing:** the images are resized, cleaned and scaled before training.
2.  **First version (this folder):** a CNN written by hand with `CuPy`, including the convolution, pooling and training steps. It is compared with MobileNetV2 (transfer learning).
3.  **Second version (`new_version`):** a deeper Keras CNN and a new MobileNetV2 model, with data augmentation.
4.  **Evaluation:** accuracy, precision, recall, F1-score and a confusion matrix for each model.
5.  **Web app:** each version has a Streamlit app. You upload a picture and it shows the name of the sign.

## 2. Dataset
*   **Source:** GTSRB (German Traffic Sign Recognition Benchmark)
*   **Classes:** 43 different traffic sign categories.
*   **Condition:** Raw images heavily varying in illumination and size.

## 3. Preprocessing Pipeline
1.  **Resize:** All images are resized to `32x32` pixels to ensure uniform input dimensions.
2.  **Grayscale Conversion:** Reduces computational complexity by converting 3-channel RGB to 1-channel.
3.  **Histogram Equalization:** Enhances contrast to mitigate the severe lighting variations in the raw dataset.
4.  **Normalization:** Pixel values are scaled to a `[0, 1]` range for numerical stability during matrix operations.

## 4. Model Architecture (Built from Scratch)
*   **Convolutional Layer:** Extracts spatial features using a custom 3x3 filter.
*   **ReLU Activation:** Introduces non-linearity.
*   **Max Pooling:** Downsamples the feature map using a 2x2 window with a stride of 2.
*   **Flatten:** Reshapes the 2D feature map into a 1D vector.
*   **Dense (Fully Connected) Layer:** Computes logits for the 43 classes.
*   **Softmax:** Converts logits into class probabilities.

## 5. Evaluation & Results
The model is evaluated using standard classification metrics (Accuracy, Precision, Recall, F1-Score). A Confusion Matrix is generated via `seaborn` to visualize per-class performance.

| Version | Model | Test images | Accuracy |
|---|---|---|---|
| First | Custom CNN (`CuPy`) | 12,630 (official test set) | 82.20% |
| First | MobileNetV2 | 12,630 (official test set) | 72.00% |
| Second | Scratch CNN (Keras) | 5,882 (15% split) | 99.90% |
| Second | MobileNetV2 | 5,882 (15% split) | 84.14% |

These numbers are from the two project reports. The two versions were tested on different images, so compare models inside the same version.

| Accuracy, second version | Confusion matrix, scratch CNN |
|---|---|
| ![Accuracy chart](new_version/results/accuracy_comparison_chart.png) | ![Confusion matrix](new_version/results/cm_scratch_cnn.png) |

## 6. Deployment
A web application is provided using **Streamlit**. It allows users to upload raw traffic sign images and performs real-time preprocessing and inference using the custom trained CNN weights.

![The app of the first version](docs/screenshots/first-app.png)

### How to Run
**Second version** (works on any computer):
```bash
cd new_version
pip install -r requirements.txt
streamlit run app.py
```

**First version** (needs an NVIDIA graphics card, because the model runs on `CuPy`):
```bash
pip install -r requirements.txt
python main.py
streamlit run app.py
```

## 7. Project Files

| File or folder | Contents |
|---|---|
| `preprocessing.py`, `model_logic.py` | Image preprocessing and the CNN written by hand |
| `main.py`, `transfer_learning.py`, `evaluate.py` | Training and evaluation of the first version |
| `app.py`, `model_weights.pkl` | The first web app and its trained weights |
| `new_version` | The second version: code, trained models, results and web app |
| `Traffic_Sign_Recognition_Report.pdf` | The report of the first version |
| `new_version/results` | The report, charts and scores of the second version |
| `docs` | Pictures and the demo video |

The dataset is not included. The trained models are, so the apps run without training.

## 8. License
[MIT](LICENSE)
