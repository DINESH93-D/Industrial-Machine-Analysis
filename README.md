# ⚙️ Industrial Machine Analysis

### Machine Performance & Predictive Maintenance Dashboard

An interactive data analytics and machine learning project designed to analyze industrial machine performance, identify failure patterns, and support predictive maintenance.

## 📌 Project Overview

This project uses the **AI4I 2020 Predictive Maintenance Dataset** to explore machine operating conditions, analyze failure patterns, and predict potential machine failures using Machine Learning.

The project combines Python, Data Analytics, Data Visualization, and Machine Learning in an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze industrial machine performance.
- Identify machine failure patterns.
- Compare failure rates across machine types.
- Visualize sensor readings.
- Build a machine failure prediction model.
- Support data-driven predictive maintenance.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data Analysis |
| NumPy | Numerical Computing |
| Matplotlib | Data Visualization |
| Plotly | Interactive Charts |
| Scikit-learn | Machine Learning |
| Streamlit | Interactive Dashboard |

## 📊 Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

- Total Records: 10,000
- Total Features: 14
- Machine Failures: 339
- Failure Rate: 3.39%

## 🚀 Dashboard Features

- Dataset overview and key performance indicators.
- Machine failure distribution.
- Machine type failure analysis.
- Failure type analysis.
- Sensor reading comparison.
- Interactive machine failure prediction interface.
- Machine type filtering.

## 🤖 Machine Learning

**Algorithm:** Random Forest Classifier

Model evaluation results:

- Training Records: 8,000
- Testing Records: 2,000
- Model Accuracy: 98%

The model was trained to classify machine failure conditions using industrial sensor and operating data.

## 📁 Project Structure

```text
Industrial_Machine_Analysis/
│
├── dataset/
│   └── ai4i2020.csv
│
├── analysis.py
├── app.py
├── train_model.py
├── visualization.py
├── machine_failure_model.pkl
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/DINESH93-D/Industrial-Machine-Analysis.git
```

### 2. Navigate to the project

```bash
cd Industrial-Machine-Analysis
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib plotly scikit-learn streamlit joblib
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

### 5. Open in browser

```text
http://localhost:8501
```

## 📈 Model Training

To train the machine learning model again:

```bash
python train_model.py
```

## 💡 Key Learning Outcomes

- Practical data analysis using Python.
- Exploratory Data Analysis (EDA).
- Industrial data visualization.
- Machine learning model development.
- Predictive maintenance concepts.
- Interactive dashboard development.

## 👨‍💻 Author

**Dinesh Kumar V**

Mechanical Engineering Undergraduate | Interested in AI, Data Analytics & Technology

GitHub: [DINESH93-D](https://github.com/DINESH93-D)

---

⭐ If you find this project interesting, feel free to explore the repository!