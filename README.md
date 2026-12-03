# 🦋 Butterfly Image Classification

A deep learning-based computer vision project built to classify images of **75 different butterfly species** using Transfer Learning with **MobileNetV2**.

---

## 📋 Overview
This project automates the identification of butterfly species from images. By leveraging pre-trained convolutional neural network weights (MobileNetV2) alongside data augmentation and regularization techniques, the model efficiently extracts visual features and categorizes butterfly species with high accuracy.

---

## 📊 Dataset Details
The dataset (`archive.zip`) contains labeled images mapped via `Training_set.csv`:
- **Total Training Images:** 6,499
- **Total Classes (Species):** 75 (e.g., *Monarch*, *Southern Dogface*, *Adonis*, *Brown Siproeta*, *Green Celled Cattleheart*)
- **Image Resolution:** Resized to `224 × 224` pixels (RGB)

---

## 🛠️ Tech Stack & Libraries
- **Language:** Python 3
- **Deep Learning:** TensorFlow, Keras
- **Data Processing & ML:** NumPy, Pandas, Scikit-learn (`LabelEncoder`, `train_test_split`)
- **Image Processing:** OpenCV (`cv2`)
- **Visualization:** Matplotlib, Seaborn

---

## ⚙️ Pipeline & Methodology
1. **Data Extraction & Exploration:** Extracts `archive.zip` and inspects class distributions from `Training_set.csv`.
2. **Label Encoding:** Converts 75 categorical species names into numerical labels (`0` to `74`) using `LabelEncoder`.
3. **Image Preprocessing:** Loads images in RGB format and resizes them to `224 × 224` to match MobileNetV2 input dimensions.
4. **Data Augmentation:** Applies real-time transformations (`RandomFlip`, `RandomRotation`, `RandomZoom`) to reduce overfitting and improve generalization.
5. **Model Architecture:**
   - **Base Model:** Pre-trained **MobileNetV2** (Transfer Learning)
   - **Classification Head:** `GlobalAveragePooling2D` -> `Dropout` -> `Dense` output layer (75 units)
6. **Training & Optimization:** Uses `EarlyStopping` callback to monitor validation performance and prevent overfitting.

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/butterfly-image-classification.git](https://github.com/your-username/butterfly-image-classification.git)
cd butterfly-image-classification






Butterfly model - https://drive.google.com/drive/folders/1jyiya0IboU6vkIQDixn4VrGIf1NkuzSL?usp=drive_link

