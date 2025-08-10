This project builds a machine learning model to predict whether a patient is likely to have heart disease based on clinical and demographic features. The model uses medical data such as age, cholesterol level, blood pressure, heart rate, ECG results, and exercise-induced angina to classify patients as Healthy (0) or Heart Disease (1).

Objective:
To develop a predictive system that:
Analyzes patient medical parameters.
Predicts the presence of heart disease.
Assists healthcare professionals in early diagnosis.

Dataset:
The dataset contains patient records with various attributes related to heart health.

Features:

age: Age in years

sex: 0 = Female, 1 = Male

chest_pain_type: 1–4 (types of chest pain)

resting_bp_s: Resting blood pressure (mm Hg)

cholesterol: Serum cholesterol (mg/dl)

fasting_blood_sugar: 1 if >120 mg/dL, else 0

resting_ecg: Resting ECG results (0–2)

max_heart_rate: Maximum heart rate achieved

exercise_angina: 1 if exercise induced angina present

oldpeak: ST depression induced by exercise

st_slope: 1 = up, 2 = flat, 3 = down

target: 0 = No Heart Disease, 1 = Heart Disease

Technologies Used:
Python

Pandas, NumPy (data manipulation)

Matplotlib, Seaborn (visualization)

Scikit-learn (model building & evaluation)

XGBoost (optional model)

Joblib (model saving/loading)

Steps Followed
Data Loading & Exploration

Checked data types, missing values, and distributions.

Cleaned column names for consistency.

EDA (Exploratory Data Analysis)

Visualized class distribution.

Explored relationships between features and target.

Data Preprocessing

One-hot encoding for categorical variables.

Standard scaling for numerical features.

Model Building

Trained Logistic Regression, Random Forest, and XGBoost classifiers.

Compared accuracy, precision, recall, and F1-score.

Model Selection

Random Forest Classifier chosen for best balance.

Achieved 95.4% accuracy on test data.

Model Saving

Saved model as .pkl for future use.

Results
Best Model: Random Forest Classifier

Accuracy: 95.4%

Key Predictors: Age, Cholesterol, Chest Pain Type, Max Heart Rate, ST Slope

🚀 How to Run
Clone the repository:


git clone https://github.com/Jaam-3122/Heart-Disease-Detection
cd heart-disease-detection
Install dependencies:
pip install -r requirements.txt
Place dataset (dataset.csv) in the project folder.

Run training:
python train.py
Make predictions:


python predict.py --age 55 --sex 1 --cholesterol 250 ...
 Future Improvements
Integrate real-time health data monitoring.

Build a web-based interface for doctors.

Use advanced ensemble models for even higher accuracy.
