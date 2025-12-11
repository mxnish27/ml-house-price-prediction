# 🏠 House Price Prediction - ML Learning Project

A beginner-friendly Machine Learning project to learn core ML concepts through a practical house price prediction example.

## 📚 What You'll Learn

- **Data Exploration (EDA)** - Understanding your data with statistics and visualizations
- **Data Preprocessing** - Preparing data for ML (train/test split, scaling)
- **Model Training** - Building and training multiple ML models
- **Model Evaluation** - Using metrics like RMSE, MAE, R² Score
- **Feature Importance** - Understanding what drives predictions
- **Model Persistence** - Saving and loading trained models

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Navigate to the project folder:**
   ```bash
   cd C:\Users\palmanis\CascadeProjects\ml-house-price-prediction
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

5. **Open `house_price_prediction.ipynb`** and start learning!

## 📁 Project Structure

```
ml-house-price-prediction/
├── house_price_prediction.ipynb  # Main learning notebook
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── data/                         # Folder for datasets
└── models/                       # Folder for saved models
```

## 🤖 Models Covered

| Model | Description |
|-------|-------------|
| Linear Regression | Basic regression model |
| Ridge Regression | Linear regression with L2 regularization |
| Lasso Regression | Linear regression with L1 regularization |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential ensemble method |

## 📊 Key Metrics Explained

- **RMSE (Root Mean Squared Error)** - Average prediction error in dollars (lower is better)
- **MAE (Mean Absolute Error)** - Average absolute error in dollars (lower is better)
- **R² Score** - How well the model explains variance (closer to 1 is better)

## 🎯 Next Steps After This Project

1. **Hyperparameter Tuning** - Use GridSearchCV to find optimal parameters
2. **Cross-Validation** - More robust model evaluation
3. **Real Datasets** - Try Kaggle's House Prices competition
4. **Advanced Models** - Explore XGBoost, LightGBM, Neural Networks
5. **Feature Engineering** - Create new features from existing ones

## 📖 Resources for Learning

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Kaggle Learn - Intro to ML](https://www.kaggle.com/learn/intro-to-machine-learning)
- [StatQuest YouTube Channel](https://www.youtube.com/c/joshstarmer)

---

Happy Learning! 🚀
