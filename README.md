https://diamondpriceprediction-2006.streamlit.app/

# 💎 Diamond Price Prediction

## 📌 Project Overview
This project predicts the price of diamonds using Machine Learning regression algorithms. It analyzes diamond characteristics such as carat, cut, color, clarity, depth, table, and dimensions to estimate diamond prices.

## 🎯 Objective
- Analyze diamond dataset.
- Perform Exploratory Data Analysis (EDA).
- Preprocess numerical and categorical features.
- Train and compare regression models.
- Select the best-performing model.
- Predict diamond prices using a Streamlit web application.

## 📂 Dataset
**Dataset:** diamonds.csv

Features used:
- `carat`
- `cut`
- `color`
- `clarity`
- `depth`
- `table`
- `x`
- `y`
- `z`

**Target Variable:** `price`

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Models
The project can compare the following regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor

The best model is selected based on regression evaluation metrics.

## 📊 Evaluation Metrics
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score

## 📈 Streamlit Application
The Streamlit application provides:

- Dashboard
- Exploratory Data Analysis
- Model Comparison
- Diamond Price Prediction
- Bulk Prediction (if implemented)

## 📁 Project Structure

```text
Diamond_Price_Prediction/
│
├── diamonds.csv
├── train_model.py
├── app.py
├── best_model.pkl
├── model_info.json
├── model_comparison.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Train the model:

```bash
python train_model.py
```

Run Streamlit:

```bash
streamlit run app.py
```

## 🎯 Output
The application predicts the estimated diamond price based on the features entered by the user.

## 👨‍💻 Author
**Jeevan Khevalkar**

BCA Graduate | Aspiring Data Analyst & Data Scientist
