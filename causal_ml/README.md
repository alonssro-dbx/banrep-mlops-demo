# 🧁 Bakehouse Causal ML Demo

Extensión de la demo principal: pasamos de **predecir** ("¿quién es cliente de alto valor?")
a **decidir** ("¿a quién le conviene enviar un cupón?"). Para eso estimamos el
**efecto causal** de una campaña de marketing, en promedio (ATE) y por cliente (CATE / uplift).

## ¿Por qué ML causal?

Un modelo predictivo dice quién va a gastar mucho. Pero muchos de esos clientes gastarían
igual **sin** la campaña. Lo que importa para decidir es la diferencia entre lo que pasa
**con** y **sin** intervención:

```
CATE(x) = E[ Y(1) - Y(0) | X = x ]
```

## Arquitectura

```
gold.mv_customer_metrics (demo principal)
   → silver.causal_campaign_experiment (campaña simulada con confusión)
   → DoWhy: ATE + refutaciones → gold.causal_ate_summary
   → EconML: 4 modelos CATE en MLflow → UC Model Registry → Serving Endpoint
   → gold.customer_uplift (uplift + acción por cliente) → Genie Agent
```

## Datos simulados

`samples.bakehouse` no tiene un tratamiento real, por lo que `01` simula uno sobre los clientes reales:

- **Tratamiento**: recibir un cupón por email.
- **Resultado**: gasto en los 30 días siguientes.
- **Confusión**: marketing envió más cupones a clientes frecuentes y de alto gasto, así que la comparación ingenua sobreestima el efecto.
- **Heterogeneidad**: los clientes ocasionales responden más y los muy frecuentes casi no responden o responden negativamente.
- **Tamaño**: como hay ~300 clientes, se expande a 20.000 clientes sintéticos con bootstrap y ruido.

Como el efecto real (`true_effect`) es conocido, se puede medir qué tan bien lo recupera cada método.
En un caso real esa columna no existe y se elige el modelo con el **R-Score**, que no la necesita.

## Requisitos

- Haber ejecutado la demo principal hasta el pipeline, para que exista `gold.mv_customer_metrics`.
- Cluster con **Databricks Runtime ML**.
- Librerías `econml` y `dowhy`, instaladas con `%pip` al inicio de los notebooks `02`, `03` y `06`.

## Inicio Rápido

1. En cada notebook, cambiar `CATALOG = "mlops_demo_catalog"` por tu catálogo.
2. Ejecutar en orden: `00` → `01` → `02` → `03` → `04` → `05` → `06` → `07`.
3. En `07`, cambiar `WAREHOUSE_ID` por el ID de tu SQL Warehouse.

## Notebooks

| Notebook | Tipo | Descripción |
|---|---|---|
| `00_setup.sql` | SQL | Verificar prerequisitos (tabla Gold de la demo principal) |
| `01_simulate_campaign.py` | Python | Simular campaña con confusión y efecto heterogéneo conocido |
| `02_causal_analysis_dowhy.py` | Python | DoWhy: modelar, identificar, estimar ATE y refutar |
| `03_train_causal_models.py` | Python | EconML: TLearner, XLearner, LinearDML, CausalForestDML en MLflow |
| `04_register_and_serve.py` | Python | Registrar mejor modelo (R-Score) en UC + Serving Endpoint |
| `05_test_endpoint.py` | Python | Consultar el uplift de dos perfiles de cliente |
| `06_batch_uplift.py` | Python | Uplift de todos los clientes, segmentos y política de targeting |
| `07_create_genie_agent.py` | Python | Genie Agent sobre los resultados causales |

## Métricas en MLflow

| Métrica | ¿Requiere la verdad? | Significado |
|---|---|---|
| `r_score` | No | Calidad del CATE en validación (mayor es mejor). Se usa para elegir el modelo. |
| `pehe` | Sí | Error cuadrático medio del CATE contra el efecto real. |
| `ate_error` | Sí | Error absoluto del efecto promedio. |
| `top30_true_uplift` | Sí | Efecto real promedio del 30% de clientes priorizados por el modelo. |

## Segmentos de uplift (`06`)

| Segmento | Regla | Acción |
|---|---|---|
| Persuadible | uplift > costo del cupón | Enviar cupón |
| Bajo Impacto | 0 < uplift ≤ costo | No enviar |
| No Molestar | uplift ≤ 0 | No enviar |

El costo del cupón se configura con `COST_PER_CONTACT` (por defecto 5 USD).

## Supuestos causales (importante)

La identificación con backdoor asume **no confusión no observada**: todas las variables que
influyen en recibir el cupón y en el gasto están en las features. En la simulación se cumple
por construcción. En datos reales hay que justificarlo, o usar un experimento aleatorizado (A/B).
