# 🎓 Student Performance Predictor

This project is a machine learning application that predicts a student’s final grade and whether they will pass or fail based on academic and behavioral features. It includes both regression and classification models and provides a simple interactive interface using Streamlit.

---

## 📌 Project Overview

The goal of this project is to analyze student performance data and build predictive models that can estimate:

* Final exam grade (regression)
* Pass or fail outcome (classification)

The system is built end-to-end, starting from data preprocessing to model training and an interactive web application.

---

## 📊 Dataset

The dataset used is the **Student Performance Dataset** from the UCI repository.

It includes information such as:

* Study habits
* Family background
* School-related factors
* Academic grades (G1, G2, G3)

Only selected features were used for this project:

* G1
* G2
* studytime
* absences
* failures
* famsup
* internet

---

## 🧠 Machine Learning Approach

Two models were trained:

### 📈 Regression Model

* Predicts final grade (G3)
* Algorithm: Linear Regression

### ✅ Classification Model

* Predicts pass/fail status
* Threshold: G3 ≥ 10 = Pass
* Algorithm: Logistic Regression

---

## ⚙️ Project Workflow

1. Load dataset
2. Clean and preprocess data
3. Select important features
4. Train regression and classification models
5. Evaluate performance
6. Save trained models
7. Build interactive Streamlit app

---

## 🧪 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib

---

## 📁 Project Structure

```
student-performance-ml/
│
├── data/
│   └── student-mat.csv
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│
├── models/
│   ├── reg_model.pkl
│   └── clf_model.pkl
│
├── app/
│   └── app.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python main.py
```

### 3. Run the Streamlit app

```bash
streamlit run app/app.py
```

---

## 🎯 Features of the App

* User-friendly interface
* Input student academic data
* Predict final grade instantly
* Show pass/fail result clearly
* Real-time predictions using trained models

---

## 💡 Key Learnings

This project helped me understand:

* End-to-end machine learning pipeline
* Data preprocessing and feature selection
* Difference between regression and classification
* Model evaluation techniques
* How to build simple ML applications

---

## 📌 Future Improvements

* Try advanced models (Random Forest, XGBoost)
* Improve feature engineering
* Add data visualization dashboard
* Deploy as a web app (optional)

---

## 👨‍💻 Author

Built as a personal machine learning project to practice real-world ML workflows and deployment-ready applications.

---
