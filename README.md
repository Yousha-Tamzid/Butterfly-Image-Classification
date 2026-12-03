<div align="center">

# 🦋 Butterfly Image Classification (75 Species)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**An automated Deep Learning & Computer Vision system capable of identifying 75 distinct butterfly species using MobileNetV2 Transfer Learning.**

[📂 Open Project Folder (Google Drive)](https://drive.google.com/drive/folders/1jyiya0IboU6vkIQDixn4VrGIf1NkuzSL?usp=drive_link) • [📓 Open in Google Colab](https://colab.research.google.com/drive/1_x5uRaKI1ID2Jvam-0W2K0_Q5DIoOfsf?ouid=105104080237713872659) • [📦 Download Dataset (`archive.zip`)](https://drive.google.com/file/d/1EuPoFSjbRRNQ3c4JWCEfUg2fLN0f9GDh/view?usp=drivesdk)

</div>

---

## 📌 Project Overview
Manual classification of butterfly species requires deep entomological expertise due to subtle variations in wing patterns, colors, and shapes. This project solves that challenge by building an end-to-end image classification pipeline powered by **MobileNetV2** transfer learning, real-time data augmentation, and `EarlyStopping` optimization.

---

## 🔗 Quick Access Links
To run or inspect the project directly without any hassle, use the links below:

| Resource | Description | Direct Link |
| :--- | :--- | :--- |
| **Complete Project Folder** | Contains full notebook & zipped dataset | [Google Drive Folder](https://drive.google.com/drive/folders/1jyiya0IboU6vkIQDixn4VrGIf1NkuzSL?usp=drive_link) |
| **Main Notebook** | Full source code, preprocessing & training | [`butterflys.ipynb` (Colab)](https://colab.research.google.com/drive/1_x5uRaKI1ID2Jvam-0W2K0_Q5DIoOfsf?ouid=105104080237713872659) |
| **Dataset Archive** | 6,499 labeled images + `Training_set.csv` | [`archive.zip` (~226 MB)](https://drive.google.com/file/d/1EuPoFSjbRRNQ3c4JWCEfUg2fLN0f9GDh/view?usp=drivesdk) |

---

## 📊 Dataset Specifications
- **Archive File:** `archive.zip`
- **Total Labeled Images:** `6,499`
- **Total Butterfly Species (Classes):** `75`
- **Input Image Dimensions:** `224 × 224 × 3` (RGB)
- **Sample Classes:** *Monarch*, *Southern Dogface*, *Adonis*, *Brown Siproeta*, *Green Celled Cattleheart*, and 70 more.


---

## 🧠 Model Architecture & Workflow

text
[archive.zip] ──▶ [Extract & Load CSV] ──▶ [Label Encoding (0-74)] ──▶ [Resize 224×224 RGB]
                                                                               │
[75-Class Softmax Output] ◀── [Dense + Dropout + GlobalAvgPool2D] ◀── [MobileNetV2 + Augmentation]

Butterfly model - https://drive.google.com/drive/folders/1jyiya0IboU6vkIQDixn4VrGIf1NkuzSL?usp=drive_link


┌─────────────────────┬─────────────────────┬─────────────────────┐
│   [Butterfly Img]   │   [Butterfly Img]   │   [Butterfly Img]   │
│  True: MONARCH      │  True: ADONIS       │  True: DOGFACE      │
│  Pred: MONARCH ✅   │  Pred: ADONIS ✅    │  Pred: DOGFACE ✅   │
└─────────────────────┴─────────────────────┴─────────────────────┘

Butterfly-Image-Classification/
├── butterflys.ipynb      # Complete Colab/Jupyter notebook
├── archive.zip           # Zipped dataset (Images + Training_set.csv)
└── README.md             # Project documentation



👨‍💻 Author

> Yousa Tamzid Zishan

🦋Project Folder: Google Drive Link

🦋Domain: Machine Learning & Computer Vision
