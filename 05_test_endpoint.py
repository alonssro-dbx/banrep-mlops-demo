# ============================================
# 05_test_endpoint.py
# Probar el Serving Endpoint con datos de ejemplo
# ============================================
import requests, json

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")

test_data = [
    {"total_transactions": 25, "total_spend": 450, "avg_transaction_value": 18.0,
     "max_transaction_value": 120, "total_items_purchased": 200,
     "customer_lifetime_days": 28, "distinct_purchase_days": 15,
     "distinct_products": 5, "distinct_franchises": 3,
     "distinct_payment_methods": 3, "avg_quantity_per_transaction": 8.0,
     "avg_purchase_hour": 14.5, "gender_encoded": 1, "continent_encoded": 2},
    {"total_transactions": 3, "total_spend": 45, "avg_transaction_value": 15.0,
     "max_transaction_value": 21, "total_items_purchased": 15,
     "customer_lifetime_days": 5, "distinct_purchase_days": 2,
     "distinct_products": 2, "distinct_franchises": 1,
     "distinct_payment_methods": 1, "avg_quantity_per_transaction": 5.0,
     "avg_purchase_hour": 10.0, "gender_encoded": 0, "continent_encoded": 1}
]

response = requests.post(
    f"https://{host}/serving-endpoints/bakehouse-high-value-predictor/invocations",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json={"dataframe_records": test_data}
)

print("=== Resultados ===")
print(json.dumps(response.json(), indent=2))

labels = ["Cliente frecuente (esperado: Alto Valor)", "Cliente ocasional (esperado: Bajo Valor)"]
for pred, label in zip(response.json().get("predictions", []), labels):
    val = pred if isinstance(pred, (int, float)) else pred.get("prediction", pred)
    print(f"  {label}: {'✅ Alto Valor' if val == 1 else '⬜ Bajo Valor'}")
