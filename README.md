# 🧠 Brain Tumor Detection using CNN + Streamlit

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> ⚠️ **Disclaimer:** This project is for **educational and research purposes only**. It is NOT intended for clinical or medical use. Always consult a qualified healthcare professional for medical decisions.

---

## 📌 Overview

A deep learning-based web application that analyzes **brain MRI scans** and classifies them into one of four categories:

| Class | Description |
|---|---|
| 🔴 Glioma | Aggressive tumor arising from glial cells |
| 🟡 Meningioma | Benign tumor from brain's outer membrane |
| 🟢 No Tumor | Normal brain tissue, no tumor detected |
| 🟣 Pituitary | Tumor in the pituitary gland |

---

## ✨ Features

- 📤 **Upload MRI scans** (JPG, PNG, JPEG)
- 🤖 **CNN-based classification** with confidence scores
- 🔍 **Grad-CAM heatmap** — highlights the tumor region visually
- 📦 **Bounding box** around the detected tumor area
- 📊 **Confidence distribution chart** for all 4 classes
- 📄 **PDF report generator** — clinical-style report with:
  - Patient details (name, age, ID)
  - Diagnosis + ICD-10 code
  - Urgency level (High / Moderate / None)
  - Treatment & prognosis info
  - All 3 MRI images embedded
  - Doctor's notes section
- ⚙️ Adjustable confidence threshold
- 🌙 Dark mode UI

---

## 🖥️ Screenshots

> *(Add screenshots of your app here)*

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/puruvashishtha776-ai/brain-tumor-detection.git
cd brain-tumor-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the trained model
The model file (`brain_tumor_model.h5`) is too large for GitHub.
Download it from Google Drive and place it in the project root folder:

📥 **[Download brain_tumor_model.h5](https://drive.google.com/file/d/1fmFS7rLbKpdpRonvrs7BOrl8l_yHiMxa/view?usp=drive_link)**

### 4. Run the app
```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
brain-tumor-detection/
│
├── app.py                  # Streamlit web application
├── file_1.py               # Model training script
├── requirements.txt        # Python dependencies
├── brain_tumor_model.h5    # Trained CNN model (download separately)
└── README.md               # Project documentation
```

---

## 🧠 Model Architecture

Built using **TensorFlow / Keras** with the following architecture:

```
Input (128x128x3)
    ↓
Conv2D(32) → BatchNorm → MaxPooling
    ↓
Conv2D(64) → BatchNorm → MaxPooling
    ↓
Conv2D(128) → BatchNorm → MaxPooling
    ↓
Flatten → Dense(256) → Dropout(0.5)
    ↓
Dense(4, softmax)  ← 4 output classes
```

- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Augmentation:** Rotation, flip, zoom, shift
- **Early Stopping:** patience=3 on val_loss
- **Image Size:** 128 × 128

---

## 📦 Dependencies

```
tensorflow
streamlit
plotly
opencv-python
pillow
numpy
reportlab
```

---

## 📊 Dataset

Trained on the **Brain Tumor MRI Dataset** from Kaggle:
- 4 classes: Glioma, Meningioma, No Tumor, Pituitary
- Training + Testing split provided

🔗 [Kaggle Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

---

## 👤 Author

**Puru Vashishtha**
- GitHub: [@puruvashishtha776-ai](https://github.com/puruvashishtha776-ai)

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use and modify for educational purposes.

---

<p align="center">Made with ❤️ and 🧠 for educational purposes</p>
