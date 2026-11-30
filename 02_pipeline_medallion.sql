-- ============================================
-- 02_pipeline_medallion.sql
-- Notebook para Lakeflow Pipeline
-- Define: Bronze (Streaming Tables) → Silver → Gold (Materialized Views)
-- ============================================
-- ⚠️ NOTA: Las tablas usan el catálogo configurado en el Pipeline.
--          Al crear el pipeline, seleccionar el Target catalog correcto.

-- =====================
-- 🥉 CAPA BRONZE — Streaming Tables (Auto Loader)
-- =====================

CREATE TABLE IF NOT EXISTS bronze.stm_transactions
  (CONSTRAINT valid_id EXPECT (transactionID IS NOT NULL) ON VIOLATION DROP ROW)
  COMMENT 'Streaming table: transacciones crudas desde archivos CSV'
FLOW INSERT BY NAME
  SELECT
    CAST(transactionID AS BIGINT) AS transactionID,
    CAST(customerID AS BIGINT) AS customerID,
    CAST(franchiseID AS BIGINT) AS franchiseID,
    CAST(dateTime AS TIMESTAMP) AS dateTime,
    product,
    CAST(quantity AS INT) AS quantity,
    CAST(unitPrice AS DOUBLE) AS unitPrice,
    CAST(totalPrice AS DOUBLE) AS totalPrice,
    paymentMethod,
    CAST(cardNumber AS BIGINT) AS cardNumber,
    current_timestamp() AS _ingestion_timestamp,
    _metadata.file_name AS _source_file
  FROM STREAM read_files(
    '/Volumes/mlops_demo_catalog/bronze/landing_zone/transactions/',
    format => 'csv',
    header => true
  );

CREATE TABLE IF NOT EXISTS bronze.stm_customers
  (CONSTRAINT valid_customer EXPECT (customerID IS NOT NULL) ON VIOLATION DROP ROW)
  COMMENT 'Streaming table: clientes desde archivos CSV'
FLOW INSERT BY NAME
  SELECT
    CAST(customerID AS BIGINT) AS customerID,
    first_name, last_name, email_address, phone_number,
    address, city, state, country, continent,
    CAST(postal_zip_code AS BIGINT) AS postal_zip_code,
    gender,
    current_timestamp() AS _ingestion_timestamp,
    _metadata.file_name AS _source_file
  FROM STREAM read_files(
    '/Volumes/mlops_demo_catalog/bronze/landing_zone/customers/',
    format => 'csv',
    header => true
  );

CREATE TABLE IF NOT EXISTS bronze.stm_franchises
  COMMENT 'Streaming table: franquicias desde archivos CSV'
FLOW INSERT BY NAME
  SELECT
    CAST(franchiseID AS BIGINT) AS franchiseID,
    name, city, district, zipcode, country, size,
    CAST(longitude AS DOUBLE) AS longitude,
    CAST(latitude AS DOUBLE) AS latitude,
    CAST(supplierID AS BIGINT) AS supplierID,
    current_timestamp() AS _ingestion_timestamp
  FROM STREAM read_files(
    '/Volumes/mlops_demo_catalog/bronze/landing_zone/franchises/',
    format => 'csv',
    header => true
  );

CREATE TABLE IF NOT EXISTS bronze.stm_suppliers
  COMMENT 'Streaming table: proveedores desde archivos CSV'
FLOW INSERT BY NAME
  SELECT
    CAST(supplierID AS BIGINT) AS supplierID,
    name, ingredient, continent, city, district, size,
    CAST(longitude AS DOUBLE) AS longitude,
    CAST(latitude AS DOUBLE) AS latitude,
    approved,
    current_timestamp() AS _ingestion_timestamp
  FROM STREAM read_files(
    '/Volumes/mlops_demo_catalog/bronze/landing_zone/suppliers/',
    format => 'csv',
    header => true
  );


-- =====================
-- 🥈 CAPA SILVER — Materialized View
-- =====================

CREATE OR REFRESH MATERIALIZED VIEW silver.mv_transactions_enriched
  COMMENT 'Transacciones enriquecidas con cliente, franquicia y proveedor'
AS SELECT
  t.transactionID,
  t.dateTime AS transaction_datetime,
  DATE(t.dateTime) AS transaction_date,
  HOUR(t.dateTime) AS transaction_hour,
  DAYOFWEEK(t.dateTime) AS transaction_day_of_week,
  t.product, t.quantity, t.unitPrice, t.totalPrice, t.paymentMethod,
  CONCAT('****-', RIGHT(CAST(t.cardNumber AS STRING), 4)) AS masked_card,

  t.customerID,
  c.first_name, c.last_name,
  CONCAT(c.first_name, ' ', c.last_name) AS customer_name,
  c.gender,
  c.city AS customer_city,
  c.country AS customer_country,
  c.continent AS customer_continent,

  t.franchiseID,
  f.name AS franchise_name,
  f.city AS franchise_city,
  f.country AS franchise_country,
  f.size AS franchise_size,

  s.name AS supplier_name,
  s.ingredient AS supplier_ingredient,
  s.continent AS supplier_continent

FROM bronze.stm_transactions t
INNER JOIN bronze.stm_customers c ON t.customerID = c.customerID
INNER JOIN bronze.stm_franchises f ON t.franchiseID = f.franchiseID
LEFT JOIN bronze.stm_suppliers s ON f.supplierID = s.supplierID
WHERE t.totalPrice > 0 AND t.quantity > 0;


-- =====================
-- 🥇 CAPA GOLD — Materialized Views
-- =====================

CREATE OR REFRESH MATERIALIZED VIEW gold.mv_customer_metrics
  COMMENT 'Métricas por cliente para BI y ML'
AS SELECT
  customerID, customer_name, gender,
  customer_city, customer_country, customer_continent,

  COUNT(*) AS total_transactions,
  SUM(totalPrice) AS total_spend,
  AVG(totalPrice) AS avg_transaction_value,
  MAX(totalPrice) AS max_transaction_value,
  SUM(quantity) AS total_items_purchased,

  MIN(transaction_date) AS first_purchase_date,
  MAX(transaction_date) AS last_purchase_date,
  DATEDIFF(MAX(transaction_date), MIN(transaction_date)) AS customer_lifetime_days,
  COUNT(DISTINCT transaction_date) AS distinct_purchase_days,
  COUNT(DISTINCT product) AS distinct_products,
  COUNT(DISTINCT franchiseID) AS distinct_franchises,
  COUNT(DISTINCT paymentMethod) AS distinct_payment_methods,
  AVG(quantity) AS avg_quantity_per_transaction,
  ROUND(AVG(transaction_hour), 1) AS avg_purchase_hour,

  CASE WHEN SUM(totalPrice) >= 279 THEN 1 ELSE 0
  END AS is_high_value_customer

FROM silver.mv_transactions_enriched
GROUP BY customerID, customer_name, gender,
         customer_city, customer_country, customer_continent;

CREATE OR REFRESH MATERIALIZED VIEW gold.mv_franchise_performance
  COMMENT 'Performance por franquicia para dashboards'
AS SELECT
  franchiseID, franchise_name, franchise_city, franchise_country,
  franchise_size, supplier_name, supplier_ingredient,
  COUNT(*) AS total_transactions,
  COUNT(DISTINCT customerID) AS unique_customers,
  SUM(totalPrice) AS total_revenue,
  AVG(totalPrice) AS avg_transaction_value,
  COUNT(DISTINCT product) AS products_sold
FROM silver.mv_transactions_enriched
GROUP BY franchiseID, franchise_name, franchise_city, franchise_country,
         franchise_size, supplier_name, supplier_ingredient;
