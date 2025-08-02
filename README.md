# Customer Churn Prediction Using Deep Learning

A machine learning project that predicts customer churn for a telecommunications company using an Artificial Neural Network (ANN) built with TensorFlow/Keras.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Evaluation Metrics](#evaluation-metrics)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

Customer churn prediction is crucial for telecommunications companies to identify customers who are likely to cancel their services. This project implements a deep learning solution using TensorFlow/Keras to predict customer churn based on various customer attributes and usage patterns.

The model achieves approximately **77% accuracy** in predicting customer churn, helping businesses take proactive measures to retain customers.

## 📊 Dataset

The project uses the **Telco Customer Churn Dataset** (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) which contains:

- **7,043 customers** (after data cleaning: 7,032 customers)
- **21 features** including customer demographics, account information, and services
- **Target variable**: Churn (Yes/No)

### Key Features:
- **Demographics**: Gender, Senior Citizen status, Partner, Dependents
- **Account Info**: Tenure, Contract type, Payment method, Billing preferences
- **Services**: Phone service, Internet service, Online security, Tech support, etc.
- **Charges**: Monthly charges, Total charges

## ✨ Features

- **Data Preprocessing**: 
  - Handles missing values and data type conversions
  - Removes irrelevant columns (CustomerID)
  - Cleans data inconsistencies (empty TotalCharges)

- **Exploratory Data Analysis**:
  - Visualizations of customer churn patterns
  - Analysis of tenure vs churn
  - Monthly charges distribution analysis

- **Feature Engineering**:
  - Binary encoding for categorical variables
  - One-hot encoding for multi-category features
  - Feature scaling using MinMaxScaler

- **Deep Learning Model**:
  - 3-layer Neural Network
  - Binary classification with sigmoid activation
  - Adam optimizer with binary crossentropy loss

- **Model Evaluation**:
  - Confusion matrix visualization
  - Precision, Recall, and Accuracy metrics
  - Classification report

## 🛠️ Prerequisites

- Python 3.7+
- Jupyter Notebook
- Required libraries (see Installation section)

## 📦 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd customerchurn
```

2. Install required packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook churn.ipynb
```

## 🚀 Usage

1. **Data Loading**: The notebook loads the customer churn dataset
2. **Data Exploration**: Examine the dataset structure and identify data quality issues
3. **Data Preprocessing**: Clean and prepare the data for modeling
4. **Visualization**: Create histograms to understand churn patterns
5. **Feature Engineering**: Encode categorical variables and scale numerical features
6. **Model Training**: Train the neural network on the prepared data
7. **Evaluation**: Assess model performance using various metrics

### Running the Analysis

Open `churn.ipynb` in Jupyter Notebook and run all cells sequentially. The notebook is organized into clear sections:

1. Data Loading and Initial Exploration
2. Data Cleaning and Preprocessing  
3. Exploratory Data Analysis
4. Feature Engineering
5. Model Building and Training
6. Model Evaluation and Metrics

## 🏗️ Model Architecture

The neural network consists of:

```python
Sequential([
    Dense(26, input_shape=(26,), activation='relu'),  # Input layer
    Dense(15, activation='relu'),                     # Hidden layer
    Dense(1, activation='sigmoid')                    # Output layer
])
```

- **Input Layer**: 26 neurons (matching number of features)
- **Hidden Layer**: 15 neurons with ReLU activation
- **Output Layer**: 1 neuron with sigmoid activation for binary classification
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Training**: 100 epochs

## 📈 Results

### Model Performance:
- **Overall Accuracy**: ~77%
- **Training Duration**: 100 epochs
- **Test Set Size**: 20% of total data

### Confusion Matrix Results:
```
True Negatives (TN): 862
False Positives (FP): 179  
False Negatives (FN): 137
True Positives (TP): 229
```

## 📊 Evaluation Metrics

### Class-wise Performance:

**For Non-Churn Customers (Class 0):**
- **Precision**: 83% (862/(862+179))
- **Recall**: 86% (862/(862+137))

**For Churn Customers (Class 1):**
- **Precision**: 63% (229/(229+137))
- **Recall**: 56% (229/(229+179))

### Insights:
- The model performs better at identifying customers who won't churn
- There's room for improvement in detecting actual churners (Class 1)
- The model shows good overall balance between precision and recall

## 📁 Project Structure

```
customerchurn/
│
├── churn.ipynb                           # Main Jupyter notebook
├── WA_Fn-UseC_-Telco-Customer-Churn.csv # Dataset
├── README.md                            # Project documentation
└── .git/                               # Git repository files
```

## 🔄 Data Pipeline

1. **Raw Data** → Load CSV file
2. **Data Cleaning** → Remove missing values and irrelevant columns
3. **Feature Engineering** → Encode categorical variables and scale features
4. **Train/Test Split** → 80/20 split with random state
5. **Model Training** → Neural network with 100 epochs
6. **Evaluation** → Confusion matrix and performance metrics

## 🎯 Future Improvements

- **Feature Engineering**: Create additional features like customer lifetime value
- **Model Optimization**: Hyperparameter tuning, different architectures
- **Class Imbalance**: Handle using SMOTE or class weights
- **Advanced Models**: Try ensemble methods or XGBoost
- **Deployment**: Create a web application for real-time predictions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset provided by IBM Sample Data Sets
- TensorFlow/Keras documentation and community
- Scikit-learn for preprocessing utilities

---

**Note**: This project is for educational and demonstration purposes. For production use, consider additional validation, monitoring, and ethical considerations around customer data usage.
