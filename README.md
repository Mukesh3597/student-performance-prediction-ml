📌 Project Overview

This project is a complete end-to-end Machine Learning web application that predicts whether a student will Pass or Fail based on academic performance and background attributes.

The system includes data preprocessing, feature engineering, model training, evaluation, web deployment, and database integration.

🚀 Features

✅ Data Cleaning & Preprocessing

✅ Outlier Removal using IQR Method

✅ One-Hot Encoding

✅ Standard Scaling (with Data Leakage Prevention)

✅ Logistic Regression Model

✅ Cross Validation

✅ Model Evaluation (Confusion Matrix & Accuracy)

✅ Interactive Flask Web Application

✅ SQLite Database for Prediction History

✅ Modern UI Design

🧠 Machine Learning Pipeline

Data Cleaning

Outlier Removal (IQR Method)

Feature Engineering

One-Hot Encoding

Train-Test Split

Standard Scaling (Applied only on training data)

Model Training using Logistic Regression

Model Evaluation

Web Deployment using Flask

📊 Model Performance

🎯 Test Accuracy: 98.5%

🔁 Cross Validation Score: ~99%

📈 Evaluation Metric: Confusion Matrix

🛠 Tech Stack

Python

Pandas

NumPy

Scikit-learn

Flask

SQLite

HTML / CSS

📂 Project Structure
student-performance-prediction-ml/
│
├── data/                    # Dataset files
├── models/                  # Saved model & scaler
├── src/                     # Preprocessing & training scripts
├── webapp/                  # Flask application
│   ├── templates/
│   ├── app.py
│   └── db.py
├── requirements.txt
└── README.md

⚙ How to Run the Project

1️⃣ Install dependencies:

pip install -r requirements.txt


2️⃣ Train model (if needed):

python src/train_model.py


3️⃣ Run the web application:

python webapp/app.py


4️⃣ Open in browser:

http://127.0.0.1:5000/

🖥 Web Application Preview

The web interface allows users to:

Input student details

Predict Pass/Fail

View prediction history

Store results in SQLite database

📚 Key Learning Outcomes

Preventing Data Leakage during scaling

Proper Train/Test splitting

Model validation using Cross Validation

Real-world ML deployment using Flask

Database integration with Machine Learning

🔗 Author

Mukesh Pratap
BCA (Hons), Vivek University
Machine Learning & AI Enthusiast

⭐ Conclusion

This project demonstrates a complete production-ready Machine Learning workflow from raw data to deployed web application, showcasing strong fundamentals in ML, backend integration, and deployment practices.