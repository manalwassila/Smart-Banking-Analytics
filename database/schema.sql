
-- ============================================================
-- SMART BANKING MOROCCO
-- PostgreSQL Database Schema
-- Synthetic Educational Dataset v2.0
-- ============================================================
--
-- Project:
-- Credit Risk Analysis and Prediction
--
-- Team:
-- Hiba Ayatallah
-- Manal Wassila
--
-- Database: smart_banking
-- SGBD: PostgreSQL
--
-- Description:
-- This schema defines the database structure for the
-- Smart Banking Analytics project.
--
-- It includes:
--   1. Client information
--   2. Financial profiles
--   3. Credit applications
--   4. Assets
--   5. Insurance
--   6. Decision scenarios
--   7. Credit history
--   8. Repayments
--   9. Monthly credit bureau records
--
-- IMPORTANT:
-- 1. Create the tables before importing CSV files.
-- 2. Import the parent table (clients) first.
-- 3. Then import the related tables.
-- 4. Foreign keys are defined directly in this schema.
-- 5. This dataset is synthetic and intended for educational use.
--
-- ============================================================
-- SECTION 1: CLIENTS
-- ============================================================
--
-- Description:
-- Contains demographic and personal information about clients.
--
-- Primary Key: SK_ID_CURR
-- Relationship: Parent table
--

CREATE TABLE IF NOT EXISTS clients (
    SK_ID_CURR BIGINT PRIMARY KEY,

    AGE INTEGER,
    GENDER VARCHAR(5),
    MARITAL_STATUS VARCHAR(30),
    EDUCATION_LEVEL VARCHAR(30),

    CITY VARCHAR(50),

    EMPLOYMENT_STATUS VARCHAR(40),
    EMPLOYMENT_CONTRACT VARCHAR(40),
    EMPLOYMENT_YEARS NUMERIC(5,1),

    HOUSING_STATUS VARCHAR(30),
    HOUSEHOLD_SIZE INTEGER,
    DEPENDENTS INTEGER,

    BANK_TENURE_YEARS NUMERIC(5,1),
    ACCOUNT_TYPE VARCHAR(40),

    NUMBER_OF_CHILDREN INTEGER,
    DEPENDENT_CHILDREN INTEGER,
    OTHER_DEPENDENTS INTEGER,

    HAS_FINANCIAL_DEPENDENTS SMALLINT CHECK (HAS_FINANCIAL_DEPENDENTS IN (0, 1)),
    FAMILY_RESPONSIBILITY_LEVEL VARCHAR(20)
);


-- ============================================================
-- SECTION 2: FINANCIAL PROFILES
-- ============================================================
--
-- Description:
-- Contains the financial situation of each client:
-- income, expenses, debts, savings and financial ratios.
--
-- Primary Key: SK_ID_CURR
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-one
--

CREATE TABLE IF NOT EXISTS financial_profiles (
    SK_ID_CURR BIGINT PRIMARY KEY,

    MONTHLY_INCOME_MAD NUMERIC(15,2),
    MONTHLY_EXPENSES_MAD NUMERIC(15,2),
    EXISTING_DEBT_MAD NUMERIC(15,2),
    OTHER_MONTHLY_PAYMENTS_MAD NUMERIC(15,2),

    SAVINGS_MAD NUMERIC(15,2),
    AVG_ACCOUNT_BALANCE_MAD NUMERIC(15,2),

    INCOME_SOURCE VARCHAR(50),

    MONTHLY_FAMILY_EXPENSES_MAD NUMERIC(15,2),
    ADDITIONAL_MONTHLY_INCOME_MAD NUMERIC(15,2),
    HOUSEHOLD_MONTHLY_INCOME_MAD NUMERIC(15,2),

    TOTAL_MONTHLY_COMMITMENTS_MAD NUMERIC(15,2),
    DISPOSABLE_INCOME_MAD NUMERIC(15,2),

    HOUSEHOLD_EXPENSE_RATIO NUMERIC(12,4),
    SAVINGS_TO_MONTHLY_INCOME NUMERIC(12,4),

    CONSTRAINT fk_financial_profiles_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 3: CREDIT APPLICATIONS
-- ============================================================
--
-- Description:
-- Contains credit applications and the target variable
-- used for supervised machine learning.
--
-- TARGET:
--   0 = No synthetic default
--   1 = Synthetic default
--
-- IMPORTANT FOR MACHINE LEARNING:
-- TARGET and TARGET_LABEL must not be used as input features.
--
-- Primary Key: SK_ID_CURR
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-one in the current dataset
--

CREATE TABLE IF NOT EXISTS credit_applications (
    SK_ID_CURR BIGINT PRIMARY KEY,

    APPLICATION_DATE DATE,
    CREDIT_TYPE VARCHAR(40),

    AMOUNT_REQUESTED_MAD NUMERIC(15,2),
    CREDIT_TERM_MONTHS INTEGER,
    INTEREST_RATE_ANNUAL_PCT NUMERIC(8,4),

    ESTIMATED_MONTHLY_INSTALLMENT_MAD NUMERIC(15,2),

    CREDIT_TO_ANNUAL_INCOME NUMERIC(12,4),
    PAYMENT_TO_INCOME_RATIO NUMERIC(12,4),
    DEBT_TO_INCOME_RATIO NUMERIC(12,4),

    TARGET SMALLINT NOT NULL CHECK (TARGET IN (0, 1)),
    TARGET_LABEL VARCHAR(80),

    CONSTRAINT fk_credit_applications_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 4: ASSETS
-- ============================================================
--
-- Description:
-- Contains information about client assets and properties.
--
-- Primary Key: SK_ID_CURR
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-one
--

CREATE TABLE IF NOT EXISTS assets (
    SK_ID_CURR BIGINT PRIMARY KEY,

    OWNS_PROPERTY SMALLINT CHECK (OWNS_PROPERTY IN (0, 1)),
    NUMBER_OF_PROPERTIES INTEGER,
    PROPERTY_TYPE VARCHAR(40),

    TOTAL_PROPERTY_VALUE_MAD NUMERIC(15,2),
    PROPERTY_FULLY_PAID SMALLINT CHECK (PROPERTY_FULLY_PAID IN (0, 1)),

    OUTSTANDING_MORTGAGE_MAD NUMERIC(15,2),
    MONTHLY_RENTAL_INCOME_MAD NUMERIC(15,2),

    OTHER_FINANCIAL_ASSETS_MAD NUMERIC(15,2),
    NET_PROPERTY_VALUE_MAD NUMERIC(15,2),

    CONSTRAINT fk_assets_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 5: INSURANCE
-- ============================================================
--
-- Description:
-- Contains client insurance information and coverage amounts.
--
-- Primary Key: SK_ID_CURR
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-one
--

CREATE TABLE IF NOT EXISTS insurance (
    SK_ID_CURR BIGINT PRIMARY KEY,

    HAS_LIFE_INSURANCE SMALLINT CHECK (HAS_LIFE_INSURANCE IN (0, 1)),
    HAS_LOAN_PROTECTION_INSURANCE SMALLINT CHECK (HAS_LOAN_PROTECTION_INSURANCE IN (0, 1)),

    LIFE_COVERAGE_AMOUNT_MAD NUMERIC(15,2),
    LOAN_PROTECTION_COVERAGE_AMOUNT_MAD NUMERIC(15,2),

    TOTAL_MONTHLY_INSURANCE_PREMIUM_MAD NUMERIC(15,2),

    INSURANCE_CONTRACT_STATUS VARCHAR(50),

    CONSTRAINT fk_insurance_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 6: DECISION SCENARIOS
-- ============================================================
--
-- Description:
-- Contains illustrative synthetic financing scenarios.
--
-- IMPORTANT:
-- These recommendations are not the actual ML target.
-- They must not be used as features to predict TARGET.
-- Final financing decisions require human validation.
--
-- Primary Key: SK_ID_CURR
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-one
--

CREATE TABLE IF NOT EXISTS decision_scenarios (
    SK_ID_CURR BIGINT PRIMARY KEY,

    DEMO_RISK_SCORE NUMERIC(12,4),
    DEMO_RISK_LEVEL VARCHAR(20),

    MAX_AFFORDABLE_MONTHLY_INSTALLMENT_MAD NUMERIC(15,2),
    MAX_AFFORDABLE_LOAN_AMOUNT_MAD NUMERIC(15,2),

    RECOMMENDED_DECISION VARCHAR(40),
    RECOMMENDED_FINANCING_RATIO NUMERIC(12,4),
    RECOMMENDED_LOAN_AMOUNT_MAD NUMERIC(15,2),

    PROPOSED_ANNUAL_INTEREST_RATE_PCT NUMERIC(8,4),
    ESTIMATED_NEW_MONTHLY_INSTALLMENT_MAD NUMERIC(15,2),

    HUMAN_VALIDATION_STATUS VARCHAR(50),
    POLICY_SCENARIO_VERSION VARCHAR(40),

    CONSTRAINT fk_decision_scenarios_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 7: CREDIT HISTORY
-- ============================================================
--
-- Description:
-- Contains historical credit information for each client.
--
-- One client can have multiple credit records.
--
-- Primary Key: SK_ID_BUREAU
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-many
--

CREATE TABLE IF NOT EXISTS credit_history (
    SK_ID_BUREAU BIGINT PRIMARY KEY,

    SK_ID_CURR BIGINT NOT NULL,

    CREDIT_TYPE VARCHAR(100),
    CREDIT_AMOUNT_MAD NUMERIC(15,2),
    CREDIT_TERM_MONTHS INTEGER,

    CREDIT_START_DATE DATE,
    CREDIT_STATUS VARCHAR(100),

    OVERDUE_DAYS_MAX INTEGER,
    OUTSTANDING_BALANCE_MAD NUMERIC(15,2),

    CONSTRAINT fk_credit_history_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 8: REPAYMENTS
-- ============================================================
--
-- Description:
-- Contains repayment and instalment information.
--
-- One client can have multiple repayment records.
--
-- Primary Key: SK_ID_INSTALMENT
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-many
--

CREATE TABLE IF NOT EXISTS repayments (
    SK_ID_INSTALMENT BIGINT PRIMARY KEY,

    SK_ID_CURR BIGINT NOT NULL,

    INSTALMENT_NUMBER INTEGER,

    DUE_DATE DATE,
    PAYMENT_DATE DATE,

    AMOUNT_DUE_MAD NUMERIC(15,2),
    AMOUNT_PAID_MAD NUMERIC(15,2),

    PAYMENT_DELAY_DAYS INTEGER,

    IS_LATE_PAYMENT BOOLEAN,
    IS_PARTIAL_PAYMENT BOOLEAN,

    CONSTRAINT fk_repayments_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 9: BUREAU MONTHLY
-- ============================================================
--
-- Description:
-- Contains monthly credit bureau indicators for each client.
--
-- One client can have multiple monthly records.
--
-- Primary Key: SK_ID_MONTH
-- Foreign Key: SK_ID_CURR -> clients(SK_ID_CURR)
-- Relationship: One-to-many
--

CREATE TABLE IF NOT EXISTS bureau_monthly (
    SK_ID_MONTH BIGINT PRIMARY KEY,

    SK_ID_CURR BIGINT NOT NULL,

    MONTH_DATE DATE,

    UTILIZATION_RATE NUMERIC(12,4),

    ACCOUNT_BALANCE_MAD NUMERIC(15,2),
    OVERDUE_AMOUNT_MAD NUMERIC(15,2),

    ACTIVE_CREDIT_COUNT INTEGER,
    MISSED_PAYMENT_COUNT_12M INTEGER,

    CONSTRAINT fk_bureau_monthly_client
        FOREIGN KEY (SK_ID_CURR)
        REFERENCES clients(SK_ID_CURR)
);


-- ============================================================
-- SECTION 10: INDEXES
-- ============================================================
--
-- Description:
-- Indexes improve query performance when joining tables
-- using the client identifier.
--

CREATE INDEX IF NOT EXISTS idx_financial_profiles_client
    ON financial_profiles(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_credit_applications_client
    ON credit_applications(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_assets_client
    ON assets(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_insurance_client
    ON insurance(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_decision_scenarios_client
    ON decision_scenarios(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_credit_history_client
    ON credit_history(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_repayments_client
    ON repayments(SK_ID_CURR);

CREATE INDEX IF NOT EXISTS idx_bureau_monthly_client
    ON bureau_monthly(SK_ID_CURR);


-- Additional indexes for date-based analysis

CREATE INDEX IF NOT EXISTS idx_credit_applications_date
    ON credit_applications(APPLICATION_DATE);

CREATE INDEX IF NOT EXISTS idx_repayments_due_date
    ON repayments(DUE_DATE);

CREATE INDEX IF NOT EXISTS idx_bureau_monthly_date
    ON bureau_monthly(MONTH_DATE);


-- ============================================================
-- SECTION 11: END OF SCHEMA
-- ============================================================
--
-- Tables created: 9
-- Primary keys: 9
-- Foreign keys: 8
-- Indexes: 11
--
-- NEXT STEPS:
-- 1. Execute this SQL script in PostgreSQL.
-- 2. Verify that all 9 tables exist.
-- 3. Import the 9 CSV files.
-- 4. Verify imported row counts.
-- 5. Prepare the ETL pipeline with Python.
--
-- ============================================================
