# crop-yield-prediction-system
Machine Learning based Crop Yield Prediction System with EDA, statistical analysis, and Flask web interface.

# 🌾 Crop Yield Prediction System

## 📌 Overview

This project is a **Machine Learning-based Crop Yield Prediction System** that analyzes agricultural data and predicts crop yield based on environmental and farming factors.

The system combines:

* Exploratory Data Analysis (EDA)
* Statistical Analysis
* Machine Learning (Random Forest)
* Web Interface using Flask

---

## 🎯 Objectives

* Analyze agricultural data and identify patterns
* Perform statistical testing on crop-related factors
* Build a predictive model for crop yield
* Provide an interactive system for yield prediction

---

## 📊 Dataset

The dataset includes the following features:

* State
* Crop Name
* Year
* Area
* Production
* Rainfall (mm)
* Temperature
* Irrigation (%)
* Fertilizer (kg per hectare)
* Season

### Feature Engineering:

A new feature **Yield** is created:

```
Yield = Production / Area
```

---

## 🧹 Data Preprocessing

* Removed missing values and duplicates
* Standardized crop names
* Added realistic temperature values
* Encoded categorical variables

---

## 📈 Exploratory Data Analysis (EDA)

The project includes multiple visualizations:

* Correlation Heatmap
* Scatter Plots (Rainfall vs Yield, Temperature vs Yield)
* Boxplot (Season vs Yield)
* Histogram (Yield Distribution)
* Bar Charts (Top Crops and States)
* Line Chart (Production Trend)
* Feature Importance

---

## 🧪 Statistical Analysis

* **T-Test** → Compare yield between seasons
* **Z-Test** → Analyze mean yield
* **Chi-Square Test** → Relationship between crop type and season

---

## 🤖 Machine Learning Model

* Model Used: **Random Forest Regression**
* Handles non-linear relationships
* Provides better prediction accuracy

---

## 📊 Model Evaluation

The model is evaluated using:

* MAE (Mean Absolute Error)
* MSE (Mean Squared Error)
* RMSE (Root Mean Squared Error)
* R² Score

---

## 🎯 Prediction System

Users can input:

* State
* Crop Name
* Year
* Area
* Rainfall
* Temperature
* Irrigation
* Fertilizer
* Season

The system predicts the **expected crop yield**.

---

## 🌐 Web Application

Built using **Flask**, the web interface:

* Displays visualizations
* Shows model metrics
* Accepts user input
* Returns predicted yield

---

## 🛠️ Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* SciPy, Statsmodels
* Flask
* HTML, CSS, JavaScript

---

## 📌 Key Insights

* Production has a strong influence on yield
* Area increases production but not always efficiency
* Seasonal factors impact crop performance
* Environmental variables show moderate influence

---

## 🚀 Future Improvements

* Add real-time weather data
* Improve model accuracy
* Expand dataset
* Deploy as a full web application

---

## 💡 Conclusion

This project demonstrates how data science and machine learning can be applied in agriculture to improve decision-making and productivity.

---

## 📬 Contact

Feel free to connect or provide feedback!
