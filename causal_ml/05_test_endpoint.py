# ============================================
# causal_ml/05_test_endpoint.py
# Probar el endpoint de uplift: ¿cuánto gasto ADICIONAL genera el cupón?
# ============================================
import requests, json

token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
host = spark.conf.get("spark.databricks.workspaceUrl")

test_data = [
    # Cliente ocasional con variedad de productos → debería responder al cupón
    {"total_transactions": 3, "total_spend": 60, "avg_transaction_value": 20.0,
     "max_transaction_value": 30, "total_items_purchased": 15,
     "customer_lifetime_days": 10, "distinct_purchase_days": 3,
     "distinct_products": 5, "distinct_franchises": 2,
     "distinct_payment_methods": 2, "avg_quantity_per_transaction": 5.0,
     "avg_purchase_hour": 10.0},
    # Cliente muy frecuente → compra igual sin cupón ("sleeping dog")
    {"total_transactions": 25, "total_spend": 450, "avg_transaction_value": 18.0,
     "max_transaction_value": 120, "total_items_purchased": 200,
     "customer_lifetime_days": 28, "distinct_purchase_days": 15,
     "distinct_products": 2, "distinct_franchises": 3,
     "distinct_payment_methods": 3, "avg_quantity_per_transaction": 8.0,
     "avg_purchase_hour": 16.0},
]

response = requests.post(
    f"https://{host}/serving-endpoints/bakehouse-campaign-uplift/invocations",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json={"dataframe_records": test_data}
)

print("=== Resultados ===")
print(json.dumps(response.json(), indent=2))

COST_PER_CONTACT = 5.0  # costo del cupón + envío (USD)
labels = ["Cliente ocasional (esperado: uplift alto)",
          "Cliente muy frecuente (esperado: uplift bajo/negativo)"]
for pred, label in zip(response.json().get("predictions", []), labels):
    cate = pred.get("cate") if isinstance(pred, dict) else pred
    action = "📧 Enviar cupón" if cate > COST_PER_CONTACT else "🚫 No enviar"
    print(f"  {label}: efecto estimado = {cate:+.2f} USD → {action}")
