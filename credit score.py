import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from imblearn.over_sampling import SMOTE

df = pd.read_csv("credit_score.csv")

print("Dataset Shape:", df.shape)
print(df.head())

drop_cols = ["CUST_ID"]
if "CREDIT_SCORE" in df.columns:
    drop_cols.append("CREDIT_SCORE")

X = df.drop(columns=drop_cols + ["DEFAULT"])

y = df["DEFAULT"]

num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object', 'string']).columns

num_imputer = SimpleImputer(strategy="median")
X[num_cols] = num_imputer.fit_transform(X[num_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

encoder = LabelEncoder()

for col in cat_cols:
    X[col] = encoder.fit_transform(X[col].astype(str))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nTraining samples after SMOTE:", X_train.shape)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy :", round(accuracy_score(y_test, y_pred),4))

print("Precision:", round(precision_score(y_test, y_pred),4))

print("Recall   :", round(recall_score(y_test, y_pred),4))

print("F1 Score :", round(f1_score(y_test, y_pred),4))

print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob),4))

print("\nConfusion Matrix")

cm = confusion_matrix(y_test, y_pred)

print(cm)

print("\nClassification Report")

print(classification_report(y_test, y_pred))

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features\n")

print(importance.head(10))

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)

plt.title("Confusion Matrix")

plt.show()

RocCurveDisplay.from_estimator(model, X_test, y_test)

plt.title("ROC Curve")

plt.show()

top = importance.head(10)

plt.figure(figsize=(8,5))

plt.barh(top["Feature"], top["Importance"])

plt.xlabel("Importance")

plt.ylabel("Features")

plt.title("Top 10 Important Features")

plt.gca().invert_yaxis()

plt.show()