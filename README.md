# ☕ Coffee Bean Quality Grading

## Deep Learning Based Coffee Bean Classification System

### 1. Project Overview

Coffee Bean Quality Grading is a deep learning project that classifies coffee bean images into four categories:

- Dark
- Green
- Light
- Medium

The project uses multiple deep learning architectures to classify coffee beans and compare their performance through accuracy and loss graphs.

### 2. Technologies Used

- Python
- TensorFlow and Keras
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- PyCharm
- Git and GitHub

### 3. Dataset Information

The dataset contains four coffee bean categories.

| Dataset | Images |
|---|---:|
| Training | 1,200 |
| Testing | 400 |
| Total | 1,600 |

Each category contains 300 training images and 100 testing images.

### 4. Deep Learning Models

The project implements five models:

1. Custom CNN
2. Multilayer Perceptron (MLP)
3. ResNet50
4. EfficientNetB0
5. ConvNeXt-Tiny

### 5. Project Modules

- AND Gate using Perceptron
- OR Gate using Perceptron
- XOR Gate using Multilayer Perceptron
- Coffee Bean Categories
- Dataset Loading
- Exploratory Data Analysis
- Image Classification
- Model Performance Comparison
- Accuracy and Loss Visualization

### 6. Project Structure

```text
Coffee_Bean_Quality_Grading/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── models/
│   ├── coffee_bean_cnn.keras
│   ├── coffee_bean_mlp.keras
│   ├── coffee_bean_resnet50.keras
│   ├── coffee_bean_efficientnetb0.keras
│   └── coffee_bean_convnext_tiny.keras
│
├── graphs/
│
├── model_histories/
│
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate_model.py
│   ├── preprocessing.py
│   ├── save_history.py
│   ├── train_model.py
│   ├── train_mlp.py
│   ├── train_resnet.py
│   ├── train_efficientnet.py
│   └── train_convnext.py
│
├── app.py
├── model_metrics.json
├── requirements.txt
└── README.md
```

### 7. Installation

Clone the repository:

```bash
git clone https://github.com/Vyshu353/Coffee_Bean_Quality_Grading.git
```

Navigate to the project directory:

```bash
cd Coffee_Bean_Quality_Grading
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Make sure the dataset and trained model files are placed in their respective folders.

### 8. Run the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

### 9. Model Visualization

The project includes:

- Training accuracy graphs
- Validation accuracy graphs
- Training loss graphs
- Validation loss graphs
- Overall model comparison graphs

Graph images are stored in the `graphs/` folder, and training histories are stored in `model_histories/`.

### 10. GitHub Repository

Repository: https://github.com/Vyshu353/Coffee_Bean_Quality_Grading

### 11. Conclusion

This project demonstrates how deep learning techniques can be applied to coffee bean image classification. It provides an interactive Streamlit dashboard to explore datasets, test models, predict coffee bean categories and compare model performance.