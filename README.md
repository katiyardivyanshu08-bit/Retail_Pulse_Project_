# 📊  RetailPulse Customer Segmentation & Sales Forecasting System

**RetailPulse** is a machine-learning-powered retail analytics dashboard built with Python and Streamlit. It helps businesses understand customer behaviour, identify customer segments, estimate annual customer spending, and discover meaningful patterns in retail data.

The project combines data preprocessing, machine learning, exploratory data analysis (EDA), and interactive visualizations to transform raw customer data into useful business insights.

---

## 🎯 Project Objectives

- Analyze customer purchasing behaviour and spending patterns.
- Identify different customer segments using Machine Learning.
- Estimate annual customer spending using Regression.
- Explore relationships between customer attributes.
- Analyze customer distributions across regions and product categories.
- Present analytical insights through an interactive dashboard.

---

## ✨ Key Features

### 1. 📌 Overview Dashboard
- Displays important customer and dataset KPIs.
- Provides an overview of customer behaviour.
- Presents interactive charts and visual summaries.

### 2. 👥 Customer Segmentation
- Uses the K-Means clustering algorithm.
- Divides customers into three segments:
  - **Premium:** Customers with relatively higher purchasing value.
  - **Regular:** Customers with moderate purchasing behaviour.
  - **Budget:** Customers with relatively lower purchasing value.
- Displays segment distribution and customer characteristics.
- Supports interactive filtering and segment analysis.

### 3. 📈 Spending Prediction
- Uses a trained regression model to estimate annual customer spending.
- Analyzes predicted spending patterns across regions and product categories.
- Identifies High, Medium, and Low predicted spending potential.
- Displays customer profiles and spending summaries.

### 4. 📊 Data Analysis (EDA)
- Interactive correlation analysis.
- Feature distributions and statistical summaries.
- Box plots and outlier detection.
- Missing-value analysis.
- Interactive scatter plot exploration.
- Relationship analysis between customer features.

### 5. 📂 Dataset Upload
- Supports uploading customer datasets through the dashboard.
- Allows analysis of an active uploaded dataset.
- Updates relevant dashboard insights based on the selected dataset.

---

## 🤖 Machine Learning Models

### 1. K-Means Clustering – Customer Segmentation

**Algorithm:** K-Means Clustering

**Input Features:**
- AnnualIncome
- AnnualPurchaseAmount
- PurchaseFrequency

**Preprocessing:**
- Median Imputation
- Standard Scaling

**Number of Clusters:** 3

**Output:**
- Premium
- Regular
- Budget

K-Means groups customers based on similarities in their income, annual purchase amount, and purchase frequency.

### 2. HistGradientBoostingRegressor – Spending Prediction

**Algorithm:** HistGradientBoostingRegressor

**Target Variable:**
- AnnualPurchaseAmount

**Input Features:**
- PurchaseFrequency
- AnnualIncome
- Recency
- CustomerTenure
- ReturnRate
- Age

**Preprocessing:**
- Median Imputation
- Standard Scaling

The trained Scikit-learn pipeline estimates annual purchase amounts using customer attributes.

**Note:** The current model estimates the annual spending amount represented in the historical training data. It is not a validated forecast of next year's revenue.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine Learning algorithms |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive dashboard development |
| Joblib / Pickle | Saving and loading trained models |
| Jupyter Notebook | Model development and experimentation |
| Git & GitHub | Version control and project hosting |

---

## 🔄 Project Workflow

```text
Customer Dataset (CSV)
        |
        v
Data Preprocessing
        |
        v
Feature Preparation
        |
        +----------------------+
        |                      |
        v                      v
  K-Means Model         Regression Model
        |                      |
        v                      v
Customer Segments      Spending Estimates
        |                      |
        +----------+-----------+
                   |
                   v
           Streamlit Dashboard
                   |
                   v
          Interactive Insights
```

---

## 💼 Potential Business Applications

RetailPulse can help businesses:

- Understand different customer purchasing groups.
- Compare spending patterns across customer segments.
- Identify regions with higher predicted customer spending.
- Analyze product category performance.
- Explore customer purchase frequency and recency.
- Support data-driven marketing and customer engagement strategies.

These are potential applications of the analysis, not guaranteed business outcomes.

---

## 🚀 Future Improvements

- Develop a time-based model for future customer spending prediction.
- Integrate a database for customer data management.
- Add automated data refresh and model monitoring.
- Deploy the dashboard to a cloud platform.
- Improve model evaluation using additional unseen datasets.
- Extend customer analytics with additional machine learning techniques.

---

## 👨‍💻 Author

**RetailPulse – AI/ML Project**

Developed using Python, Machine Learning, and Streamlit.

**GitHub Repository:**  
https://github.com/katiyardivyanshu08-bit/Retail_Pulse_Project_

---

## ⭐ Project Goal

To transform retail customer data into meaningful customer segments, spending estimates, and actionable analytical insights through Machine Learning and interactive visualization.
