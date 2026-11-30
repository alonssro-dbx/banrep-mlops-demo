# ============================================
# 03_train_model.py
# Entrenar modelos de clasificación con MLflow
# ============================================
# %pip install scikit-learn mlflow
# dbutils.library.restartPython()

# 👇 CAMBIAR AQUÍ: poner el nombre de tu catálogo
CATALOG = "mlops_demo_catalog"

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# --- Configurar experimento ---
user = spark.sql("SELECT current_user()").collect()[0][0]
experiment_name = f"/Users/{user}/demo-bakehouse-medallion-ml"
mlflow.set_experiment(experiment_name)

# --- Cargar datos desde Gold ---
df = spark.table(f"{CATALOG}.gold.mv_customer_metrics").toPandas()

# --- Preparar features ---
feature_cols = [
    "total_transactions", "total_spend", "avg_transaction_value",
    "max_transaction_value", "total_items_purchased",
    "customer_lifetime_days", "distinct_purchase_days",
    "distinct_products", "distinct_franchises",
    "distinct_payment_methods", "avg_quantity_per_transaction",
    "avg_purchase_hour"
]

le_gender = LabelEncoder()
df["gender_encoded"] = le_gender.fit_transform(df["gender"].fillna("unknown"))
le_continent = LabelEncoder()
df["continent_encoded"] = le_continent.fit_transform(df["customer_continent"].fillna("unknown"))

feature_cols_all = feature_cols + ["gender_encoded", "continent_encoded"]
X = df[feature_cols_all].fillna(0)
y = df["is_high_value_customer"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Entrenar 3 modelos ---
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
}

best_f1 = 0
best_model_name = ""

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        prec = precision_score(y_test, predictions)
        rec = recall_score(y_test, predictions)

        mlflow.log_params({"model_type": name, "n_features": len(feature_cols_all)})
        mlflow.log_metrics({"accuracy": acc, "f1_score": f1, "precision": prec, "recall": rec})
        from mlflow.models import infer_signature
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, "model", signature=signature)

        print(f"{name}: Accuracy={acc:.4f} | F1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

print(f"\n🏆 Mejor modelo: {best_model_name} (F1={best_f1:.4f})")
