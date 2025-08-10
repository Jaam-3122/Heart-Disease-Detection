import pandas as pd

df = pd.read_csv("dataset.csv")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# Clean column names
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
print("\nRenamed Columns:")
print(df.columns)


#EDA
# plot class distribution

import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

num_cols = ['age', 'resting_bp_s', 'cholesterol', 'max_heart_rate', 'oldpeak']

for col in num_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()  

#Data Preprocessing

# One-hot encode nominal categorical columns
df_encoded = pd.get_dummies(df, columns=['chest_pain_type', 'resting_ecg', 'st_slope'], drop_first=True)
from sklearn.preprocessing import StandardScaler

# List of numerical columns to scale
num_cols = ['age', 'resting_bp_s', 'cholesterol', 'max_heart_rate', 'oldpeak']

scaler = StandardScaler()
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])


X = df_encoded.drop('target', axis=1)
y = df_encoded['target']

#train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#model building 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Initialize and train the model
log_model = LogisticRegression(max_iter=1000)  # max_iter to ensure convergence
log_model.fit(X_train, y_train)

# Make predictions
y_pred = log_model.predict(X_test)

# Evaluate the model
print("\nLogistic Regression Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


#More models

#RandomForest
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Evaluation:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

#xgBoost
from xgboost import XGBClassifier

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

print("\nXGBoost Evaluation:")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print("\nClassification Report:")
print(classification_report(y_test, xgb_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))


#visualize important feature
import matplotlib.pyplot as plt

importances = rf_model.feature_importances_
features = X.columns

# Sort features by importance
sorted_indices = importances.argsort()[::-1]

plt.figure(figsize=(10, 6))
plt.title("Feature Importance (Random Forest)")
plt.bar(range(X.shape[1]), importances[sorted_indices])
plt.xticks(range(X.shape[1]), features[sorted_indices], rotation=90)
plt.tight_layout()
plt.show()



import joblib

joblib.dump(rf_model, 'heart_disease_rf_model.pkl')

#to load
model = joblib.load('heart_disease_rf_model.pkl')
