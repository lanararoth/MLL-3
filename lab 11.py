import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load Dataset
data = pd.read_csv("Fraud_Data.csv")

# 2. Convert datetime columns
data["signup_time"] = pd.to_datetime(data["signup_time"])
data["purchase_time"] = pd.to_datetime(data["purchase_time"])

# 3. Split signup_time into date & time
data["signup_date"] = data["signup_time"].dt.date
data["signup_clock"] = data["signup_time"].dt.time

# 4. Split purchase_time into date & time
data["purchase_date"] = data["purchase_time"].dt.date
data["purchase_clock"] = data["purchase_time"].dt.time

# Drop original datetime columns
data.drop(columns=["signup_time", "purchase_time"], inplace=True)

# 5. Convert date & time to numeric (ML-ready)
data["signup_date"] = pd.to_datetime(data["signup_date"]).map(pd.Timestamp.toordinal)
data["purchase_date"] = pd.to_datetime(data["purchase_date"]).map(pd.Timestamp.toordinal)

data["signup_clock"] = data["signup_clock"].apply(
    lambda x: x.hour * 3600 + x.minute * 60 + x.second
)
data["purchase_clock"] = data["purchase_clock"].apply(
    lambda x: x.hour * 3600 + x.minute * 60 + x.second
)

# 6. Encode categorical columns
data = pd.get_dummies(
    data,
    columns=["source", "browser", "sex"],
    drop_first=True
)

#Drop device_id completely
data.drop(columns=["device_id"], inplace=True)


# 7. Separate features and target
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

# 8. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 9. Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

# 10. Train & Evaluate
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    results[name] = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1-Score": f1_score(y_test, preds)
    }

# 11. Display Results
print("\n--- Online Fraud Detection Results ---\n")

for model, metrics in results.items():
    print(model)
    for m, v in metrics.items():
        print(f"  {m}: {v:.4f}")
    print()

best_model = max(results, key=lambda x: results[x]["F1-Score"])
print("Best Performing Algorithm:", best_model)


