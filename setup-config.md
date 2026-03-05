# DigitalSE Setup Script - Object Breakdown

Complete inventory of all Snowflake objects created by `setup_digitalse.sql`.

---

## Section 1: Core Infrastructure

### Role

| Object | Name | Description |
|--------|------|-------------|
| Role | `DIGITALSE_ADMIN_RL` | Administrative role for DigitalSE platform with full access to AI/ML resources |

### Warehouse

| Object | Name | Config | Description |
|--------|------|--------|-------------|
| Warehouse | `DIGITALSE_WH` | X-SMALL, auto-suspend 300s, auto-resume, 1 cluster, initially suspended | Dedicated warehouse for AI workloads, Cortex Search, and query execution |

### Database

| Object | Name | Description |
|--------|------|-------------|
| Database | `DIGITALSE` | Main database for the platform containing agents, tools, integrations, and semantic views |

### Schemas

| Schema | Description |
|--------|-------------|
| `DIGITALSE.TOOLS` | Custom tools (functions and stored procedures) |
| `DIGITALSE.AGENTS` | AI agents |
| `DIGITALSE.INTEGRATIONS` | External service integrations, secrets, and API configurations |
| `DIGITALSE.QUERY_DEMO` | Query analysis and optimization tools |
| `DIGITALSE.HORIZON_CATALOG` | Horizon Catalog AI-generated descriptions |
| `DIGITALSE.BENCHMARK` | Benchmark data and functions |
| `DIGITALSE.PUBLIC` | Default public schema (used for semantic views and account usage proxy views) |

### Grants & Ownership

| Grant Type | Target | Grantee |
|------------|--------|---------|
| GRANT ROLE | `DIGITALSE_ADMIN_RL` | Current executing user (dynamic) |
| GRANT ROLE | `DIGITALSE_ADMIN_RL` | `SYSADMIN` |
| GRANT DATABASE ROLE | `SNOWFLAKE.CORTEX_USER` | `DIGITALSE_ADMIN_RL` |
| OWNERSHIP | `DIGITALSE` (database) | `DIGITALSE_ADMIN_RL` |
| OWNERSHIP | All 6 schemas | `DIGITALSE_ADMIN_RL` |
| OWNERSHIP | `DIGITALSE_WH` | `DIGITALSE_ADMIN_RL` |

---

## Section 2: Object Management Tools (`DIGITALSE.TOOLS`)

### Stored Procedures

| Procedure | Parameters | Language | Description |
|-----------|------------|----------|-------------|
| `GET_OBJECT_DDL` | `(object_type STRING, object_name STRING, use_fully_qualified_names BOOLEAN DEFAULT TRUE)` | Python 3.12 | Universal DDL extractor for any supported Snowflake object type. Supports 24 object types (TABLE, VIEW, PROCEDURE, FUNCTION, SCHEMA, DATABASE, DYNAMIC_TABLE, etc.). Returns formatted DDL with metadata analysis. |
| `EXECUTE_DDL` | `(ddl_statement STRING, output_format STRING DEFAULT 'pretty')` | Python 3.12 | Executes DDL statements (CREATE, ALTER, DROP, TRUNCATE, GRANT, REVOKE, SHOW, DESCRIBE, USE, COMMENT). Returns JSON results with format options: `pretty`, `minified`, `table`. |
| `EXECUTE_DML` | `(dml_statement STRING, output_format STRING DEFAULT 'table')` | Python 3.12 | Executes DML statements (SELECT, INSERT, UPDATE, DELETE, MERGE). Returns results in `table`, `json`, or `summary` format. |

### Functions

| Function | Returns | Language | Description |
|----------|---------|----------|-------------|
| `LIST_SUPPORTED_DDL_TYPES()` | TABLE (object_type, is_recursive, requires_namespace, notes) | SQL | Returns a reference table of all 24 object types supported by `GET_OBJECT_DDL` with their characteristics. |

---

## Section 3: Query Analysis Tools (`DIGITALSE.QUERY_DEMO`)

### Stored Procedures

| Procedure | Schema | Parameters | Language | Description |
|-----------|--------|------------|----------|-------------|
| `QUERY_DATA_FETCHER` | `QUERY_DEMO` | `(query_id STRING, output_format STRING DEFAULT 'pretty')` | Python 3.12 | Retrieves query operator statistics via `GET_QUERY_OPERATOR_STATS()`. Returns condensed operator details including execution time breakdown, I/O metrics, pruning efficiency, spilling, join explosion detection, and summary metrics. |
| `QUERY_TEXT` | `TOOLS` | `(query_id VARCHAR)` | Python 3.12 | Retrieves query execution details from `SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY` for a specific query_id. Returns query text, user, role, warehouse size, and load percent. |

### Dropped Objects

| Statement | Object |
|-----------|--------|
| `DROP PROCEDURE IF EXISTS` | `DIGITALSE.QUERY_DEMO.QUERY_DATA_FETCHER(STRING)` (single-param overload, replaced by two-param version) |
| `DROP FUNCTION IF EXISTS` | `DIGITALSE.TOOLS.QUERY_TEXT(VARCHAR)` (replaced by procedure version) |

---

## Section 4: Prompting Tools (`DIGITALSE.QUERY_DEMO`)

### Stored Procedures

| Procedure | Parameters | Language | Description |
|-----------|------------|----------|-------------|
| `FIELD_DEFINITIONS` | *(none)* | Python 3.12 | Returns comprehensive field definitions for Snowflake query operator statistics (QUERY_ID, STEP_ID, OPERATOR_ID, OPERATOR_TYPE, OPERATOR_STATISTICS, EXECUTION_TIME_BREAKDOWN, etc.). Used as reference material for AI analysis. |
| `ANALYSIS_GUIDANCE` | *(none)* | Python 3.12 | Returns performance analysis thresholds and guidelines for execution time, table scan efficiency, join performance, and spilling. Rating scale: GREAT / GOOD / POOR / CRITICAL. |
| `QUERY_OPTIMIZE_WORKFLOW` | *(none)* | Python 3.12 | Returns a structured JSON workflow (STAR format) for guiding query optimization. Focus on Snowflake SQL only, ensuring result correctness. |

---

## Section 5: Semantic Views (`DIGITALSE.PUBLIC`)

### Proxy Views (over `SNOWFLAKE.ACCOUNT_USAGE`)

| View | Source |
|------|--------|
| `DIGITALSE.PUBLIC.COLUMN_QUERY_PRUNING_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.COLUMN_QUERY_PRUNING_HISTORY` |
| `DIGITALSE.PUBLIC.QUERY_ACCELERATION_ELIGIBLE` | `SNOWFLAKE.ACCOUNT_USAGE.QUERY_ACCELERATION_ELIGIBLE` |
| `DIGITALSE.PUBLIC.QUERY_ATTRIBUTION_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY` |
| `DIGITALSE.PUBLIC.QUERY_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY` |
| `DIGITALSE.PUBLIC.QUERY_INSIGHTS` | `SNOWFLAKE.ACCOUNT_USAGE.QUERY_INSIGHTS` |
| `DIGITALSE.PUBLIC.TABLE_PRUNING_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.TABLE_PRUNING_HISTORY` |
| `DIGITALSE.PUBLIC.TABLE_QUERY_PRUNING_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.TABLE_QUERY_PRUNING_HISTORY` |
| `DIGITALSE.PUBLIC.WAREHOUSE_LOAD_HISTORY` | `SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_LOAD_HISTORY` |

### Semantic View

| Object | Name | Description |
|--------|------|-------------|
| Semantic View | `DIGITALSE.PUBLIC.ACCOUNT_USAGE_SEMANTIC_VIEW` | Connects 8 account usage proxy views for query history analysis, attribution, insights, pruning, acceleration eligibility, and warehouse load analysis. |

**Semantic View Structure:**

- **Tables (8):** COLUMN_QUERY_PRUNING_HISTORY, QUERY_ACCELERATION_ELIGIBLE, QUERY_ATTRIBUTION_HISTORY, QUERY_HISTORY (PK: QUERY_ID), QUERY_INSIGHTS (PK: INSIGHT_INSTANCE_ID), TABLE_PRUNING_HISTORY, TABLE_QUERY_PRUNING_HISTORY, WAREHOUSE_LOAD_HISTORY
- **Relationships (2):**
  - `QUERY_HISTORY(QUERY_ID)` → `QUERY_INSIGHTS(QUERY_ID)`
  - `QUERY_HISTORY(QUERY_ID)` → `QUERY_ATTRIBUTION_HISTORY(QUERY_ID)`
- **Facts:** ~70+ metrics including bytes scanned/written/spilled, execution/compilation/elapsed times, partition counts, pruning stats, credit usage, warehouse load averages, external function stats, and more
- **Dimensions:** ~80+ dimensions including names (database, schema, warehouse, user), timestamps (start/end times, intervals), query metadata (query_id, query_hash, query_text, query_type, execution_status), and insight fields

---

## Section 6: Benchmark (`DIGITALSE.BENCHMARK`)

### Tables

| Table | Clustering | Description |
|-------|-----------|-------------|
| `DIGITALSE.BENCHMARK.BENCHMARKS` | `(WORKLOAD, WAREHOUSE_NAME)` | Gen1 vs Gen2 warehouse performance benchmarks. Stores comparison data across workload types: DML (Delete, Insert, Merge, Transaction, Update), JOINS (Exploded, Rollup, Selective, Semi-Structured), SCANS (Bloom, Clustered, Date, Expressions, Wide), SEMI (Flatten, Join, Select), WINDOW (Cohort-Rank, Daily, Sessionization). |

**BENCHMARKS Table Columns:**

| Column Group | Columns |
|-------------|---------|
| Metadata | WAREHOUSE_NAME, WORKLOAD, QUERY_LABEL, QUERIES |
| Gen1 Metrics | AVG_S, P50_S, P90_S, P99_S, GB_SCANNED |
| Gen2 Metrics | GEN2_AVG_S, GEN2_P50_S, GEN2_P90_S, GEN2_P99_S, GEN2_GB_SCANNED |
| Deltas | DELTA_AVG_S, AWS_DELTA_AWS_AVGS, GCP_DELTA_AVGS, AZURE_DELTA_AVGS |
| Query | QUERY_DESC |
| Timestamps | CREATED_AT, UPDATED_AT |

**Pre-loaded Data:** 18 benchmark records across 5 workload categories

### Functions

| Function | Returns | Language | Description |
|----------|---------|----------|-------------|
| `DIGITALSE.BENCHMARK.FN_BENCHMARK_LOOKUP_BY_QUERY` | `NUMBER(38,9)` | SQL | Uses `AI_FILTER` with `PROMPT()` to find similar SQL patterns in the benchmarks table and returns the expected Gen2 performance improvement score (AWS delta). |

---

## Section 7: Horizon Catalog (`DIGITALSE.HORIZON_CATALOG`)

### Tables

| Table | Clustering | Description |
|-------|-----------|-------------|
| `DIGITALSE.HORIZON_CATALOG.horizon_catalog_descriptions` | `(database_name, schema_name, is_current)` | Stores AI-generated descriptions for tables and columns. Supports versioning (`description_version`), currency tracking (`is_current`), and application tracking (`is_applied_as_comment`). |

**Key Columns:** id (IDENTITY), domain (TABLE/COLUMN), name, database_name, schema_name, table_name, description, description_version, is_current, is_applied_as_comment, generation_timestamp, applied_timestamp, source_metadata (VARIANT), generation_source, created_by, notes

### Views

| View | Description |
|------|-------------|
| `DIGITALSE.HORIZON_CATALOG.horizon_catalog_current_descriptions` | Filtered view showing only current (`is_current = TRUE`) descriptions |

### Stored Procedures

| Procedure | Parameters | Language | Description |
|-----------|------------|----------|-------------|
| `HORIZON_CATALOG_GENERATE_DESCRIPTIONS` | `(database_name STRING, schema_name STRING, catalog_table STRING DEFAULT '...', force_regenerate BOOLEAN DEFAULT FALSE, include_sample_data BOOLEAN DEFAULT TRUE, max_parallel_jobs INTEGER DEFAULT NULL)` | Python 3.10 | Generates AI descriptions for all base tables in a schema using `AI_GENERATE_TABLE_DESC()`. Supports parallel processing via `joblib`, versioning, force-regeneration, and skip-if-exists logic. |

### Grants

| Grant | Object | Grantee |
|-------|--------|---------|
| SELECT, INSERT, UPDATE | `horizon_catalog_descriptions` | PUBLIC |
| SELECT | `horizon_catalog_current_descriptions` | PUBLIC |

---

## Summary Totals

| Object Type | Count |
|-------------|-------|
| Roles | 1 |
| Warehouses | 1 |
| Databases | 1 |
| Schemas | 6 (+ PUBLIC) |
| Stored Procedures | 9 |
| SQL Functions (UDF/UDTF) | 2 |
| Tables | 2 |
| Standard Views | 9 |
| Semantic Views | 1 |
| Benchmark Data Records | 18 |
| Ownership/Role Grants | 11 |
| Data Grants (SELECT/INSERT/UPDATE) | 3 |
