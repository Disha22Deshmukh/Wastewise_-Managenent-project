# WASTEWISE AI
## AI-Powered Perishable Inventory Management System

## 1. Abstract

WasteWise AI is an AI-powered perishable inventory management system developed to help businesses manage products with limited shelf lives, reduce food waste, and improve inventory decisions. The system uses machine learning techniques to forecast product demand, predict expiry risks, and generate inventory and discount recommendations.

The application provides a dashboard containing inventory information, product details, sales history, waste reports, expiry-risk predictions, and model performance metrics. It is developed using React and TypeScript for the frontend and Python with FastAPI for the backend. Machine learning models are developed using Scikit-learn and related Python libraries.

The project demonstrates how artificial intelligence and data analysis can support smarter inventory management and help businesses minimize losses associated with perishable products.

## 2. Introduction

Managing perishable products is a major challenge for supermarkets, grocery stores, food retailers, and other businesses dealing with products that have limited shelf lives.

Products such as milk, yogurt, bread, vegetables, fruits, and fresh dairy items can become unsuitable for sale if they are not sold within their shelf-life period. Poor inventory management can result in unnecessary waste, financial losses, and inefficient stock planning.

Traditional inventory management systems mainly focus on recording stock quantities and sales transactions. They may not provide intelligent predictions about future demand or identify products that require immediate attention.

WasteWise AI addresses this problem by combining inventory management with machine learning. It analyzes historical inventory and sales information to identify expiry risks, estimate product demand, and provide recommendations that support better inventory decisions.

## 3. Problem Statement

Businesses that manage perishable products often face the following problems:

- Excess inventory caused by inaccurate demand estimation.
- Products approaching their expiry dates.
- Financial losses due to unsold perishable products.
- Difficulty identifying high-risk inventory batches.
- Lack of intelligent discount and stock-management recommendations.
- Limited visibility into historical sales and waste patterns.

The project aims to develop an intelligent system that uses historical data and machine learning to support demand forecasting, expiry-risk identification, and inventory optimization.

## 4. Objectives

The main objectives of WasteWise AI are:

1. To develop a centralized dashboard for monitoring perishable inventory.
2. To maintain product and inventory-batch information.
3. To predict expiry risks using a machine learning classification model.
4. To forecast product demand using historical sales information.
5. To generate inventory-management recommendations.
6. To provide simulated discount scenarios for decision support.
7. To analyze historical waste and sales information.
8. To display machine learning model evaluation metrics.
9. To provide a user-friendly interface for accessing inventory information and analytical results.

## 5. Scope of the Project

WasteWise AI focuses on perishable inventory management and machine-learning-based decision support.

The system includes:

- Product information management.
- Inventory-batch monitoring.
- Expiry-risk prediction.
- Demand forecasting.
- Inventory recommendations.
- Discount scenario analysis.
- Historical sales analysis.
- Waste reporting.
- Machine learning performance monitoring.
- Login and logout interface.

The current implementation is a working academic prototype using CSV-based datasets and API integration. It demonstrates the main system functionalities but is not yet a complete production inventory-management platform.

## 6. Technologies Used

### 6.1 Frontend Technologies

**React:** Used to build the interactive user interface and dashboard.

**TypeScript:** Used to develop structured and maintainable frontend code.

**HTML and CSS:** Used for page structure, styling, layouts, and visual components.

**Vite:** Used as the frontend development and build tool.

**Recharts:** Identified in the project technology plan for data visualization.

### 6.2 Backend Technologies

**Python:** Used for backend development and machine learning implementation.

**FastAPI:** Used to develop REST APIs and connect the frontend with backend functionality.

**Pydantic:** Used for request-data validation.

**Pandas:** Used for loading, processing, and analyzing CSV datasets.

### 6.3 Machine Learning Technologies

- Scikit-learn
- NumPy
- XGBoost
- Joblib
- Matplotlib
- Seaborn

The implemented expiry-risk model uses Logistic Regression, while the demand forecasting model uses Random Forest Regression.

### 6.4 Database Technology

MySQL Server 8.0.46 and MySQL Workbench are installed and available for database management. The database named `wastewise_db` has been created. However, application-level database connectivity and table integration have not yet been verified.

## 7. System Architecture

WasteWise AI follows a frontend-backend-machine-learning architecture.

### 7.1 Frontend Layer

The frontend is developed using React and TypeScript. It provides the dashboard and different application sections through which users can view inventory information and analytical results.

### 7.2 Backend Layer

The backend is developed using FastAPI. It receives requests from the frontend, processes input data, loads CSV datasets, invokes machine learning prediction functions, and returns JSON responses.

### 7.3 Machine Learning Layer

The machine learning layer contains trained models for expiry-risk classification and product-demand forecasting. The trained model artifacts are loaded by the backend for prediction.

### 7.4 Data Layer

The current prototype uses CSV files containing product information, inventory batches, perishable inventory records, and simulated discount scenarios.

MySQL is planned as the relational database layer for future persistent storage and management.

**System workflow:**

User → React Frontend → FastAPI Backend → CSV Data / ML Models → Prediction and Analysis Results → Frontend Dashboard.

## 8. Dataset Description

The project uses four CSV datasets stored in the machine learning data directory.

### 8.1 Products Dataset

Contains product-related information such as:

- Product ID
- Product name
- Category
- Shelf-life days
- Selling price
- Unit cost

Total records: 10 products.

### 8.2 Inventory Batches Dataset

Contains batch-level inventory information, including:

- Batch ID
- Product ID
- Category
- Received date
- Snapshot date
- Expiry date
- Initial quantity
- Remaining quantity
- Days to expiry
- Average daily sales
- Expected demand before expiry
- Selling price and unit cost
- Discount percentage
- Expiry-risk label
- Simulated actual waste units

Total records: 2,000 inventory batches.

### 8.3 Perishable Inventory Dataset

Contains historical or simulated perishable inventory and sales information, including:

- Product ID
- Date
- Category
- Opening stock
- Units received
- Units sold
- Unit price
- Discount percentage
- Days to expiry
- Temperature
- Waste units
- Stockout flag

Total records: 1,800.

### 8.4 Discount Scenarios Dataset

Contains simulated discount scenarios, including:

- Batch ID
- Product ID
- Days to expiry
- Remaining quantity
- Discount percentage
- Estimated units sold
- Estimated revenue
- Estimated gross margin

Total records: 10,000.

**Dataset summary:**

| Dataset | Number of records |
|---|---:|
| Products | 10 |
| Inventory batches | 2,000 |
| Perishable inventory | 1,800 |
| Discount scenarios | 10,000 |
| Total | 13,810 |

The inventory, waste, and discount information includes simulated data. The project therefore presents its results as a demonstration using historical and simulated datasets rather than verified live store measurements.

## 9. Machine Learning Implementation

### 9.1 Expiry-Risk Prediction

The expiry-risk prediction module identifies inventory batches that may have a high risk of remaining unsold before expiry.

The model uses Logistic Regression, a supervised classification algorithm.

**Input features:**

- Days to expiry
- Quantity remaining
- Average daily sales over seven days
- Expected demand before expiry
- Unit price
- Unit cost
- Discount percentage

**Target variable:** `expiry_risk_label`.

The dataset contains 2,000 valid records. The model uses an 80:20 training-testing split with stratification.

**Model evaluation results:**

| Metric | Result |
|---|---:|
| Accuracy | 85.50% |
| ROC-AUC | 0.9431 |
| Training records | 1,600 |
| Testing records | 400 |

The confusion matrix was:

| Actual / Predicted | 0 | 1 |
|---|---:|---:|
| 0 | 147 | 19 |
| 1 | 39 | 195 |

These are preliminary evaluation results on simulated labels. They should not be interpreted as proof of real-world prediction accuracy.

**Example prediction:**

For an inventory batch with five days to expiry and 72 units remaining, the model returned:

- Expiry-risk classification: 1
- Risk probability: 73.32%
- Risk level: High

The probability represents the model's estimated probability of high expiry risk, not model accuracy.

### 9.2 Demand Forecasting

The demand forecasting module estimates future product demand using historical sales records.

A Random Forest Regressor is used to predict the number of units expected to be sold.

The model uses historical sales information and lag-based features, including previous sales and rolling averages, together with product and date information.

The model was evaluated using a chronological training-testing split.

**Training and testing details:**

| Parameter | Value |
|---|---:|
| Total prepared rows | 1,730 |
| Number of products | 10 |
| Training records | 1,380 |
| Testing records | 350 |
| Training period ends | 23 August 2026 |
| Testing period starts | 24 August 2026 |
| Testing period ends | 27 September 2026 |

**Model evaluation results:**

| Metric | Random Forest | Baseline |
|---|---:|---:|
| MAE | 3.9142 | 5.3000 |
| RMSE | 5.0102 | 6.9777 |
| R² | 0.7096 | — |

The model achieved a lower MAE and RMSE than the baseline on the evaluation data.

The reported R² indicates that the model explains approximately 71% of the variation in the test-set target values.

These results are preliminary and based on historical/simulated sales data. Forecast dates generated from the dataset are based on the latest available historical date, not live future store data.

## 10. Application Modules

### 10.1 Login Module

Provides a login interface where users enter an email address and password before accessing the dashboard.

The current implementation performs basic frontend validation. It is a demonstration login interface and does not implement secure backend authentication.

### 10.2 Dashboard Module

Provides a centralized view of inventory information and analytical results.

It displays important inventory statistics, expiry-risk information, recommendations, and other project modules.

### 10.3 Products Module

Displays product information retrieved from the backend products API.

The API returns product IDs, product names, categories, shelf-life values, selling prices, and unit costs.

### 10.4 Inventory Management Module

Displays inventory batches and their associated information.

The inventory API retrieves records from the inventory-batches CSV file. It returns the total number of batches and the first 100 records for display.

Important fields include batch ID, product ID, quantity remaining, expiry date, days to expiry, and risk label.

### 10.5 Expiry-Risk Monitor

Uses the trained Logistic Regression model to estimate expiry risk.

Users can provide inventory-related input values, and the backend returns the predicted risk classification, probability, and risk level.

### 10.6 Demand Forecast Module

Uses the trained Random Forest model to forecast product demand.

The forecasting API supports prediction periods of 7, 14, and 30 days for a selected product.

### 10.7 AI Recommendations Module

Provides rule-based inventory suggestions using existing expiry-risk labels and stock quantities.

The module identifies batches that are classified as high risk or have low remaining quantities.

Recommendations include prioritizing high-risk batches using the First Expiry, First Out (FEFO) principle and monitoring low-stock items.

These recommendations are rule-based and are not generated by a separately trained recommendation model.

### 10.8 Discount Recommendations Module

Displays simulated discount scenarios for inventory batches.

The system filters out expired scenarios and selects the scenario with the highest estimated gross margin for each batch among the returned records.

The displayed estimated revenue, units sold, and gross margin are simulated estimates rather than verified sales outcomes.

Discount recommendations must never override food-safety or legal requirements. Expired or unsafe products must not be offered for sale.

### 10.9 Sales History Module

Displays historical or simulated sales records from the perishable inventory dataset.

The module presents information such as date, product ID, category, units sold, unit price, and discount percentage.

### 10.10 Waste Reports Module

Analyzes historical/simulated waste records and displays total waste units and waste quantities grouped by product.

The API reads the perishable inventory dataset and calculates waste totals.

The current dataset contains 1,800 records and a reported total of 2,602 waste units.

These values represent the provided historical/simulated dataset, not current store waste measurements.

### 10.11 Model Performance Metrics Module

Displays evaluation metrics for the demand forecasting and expiry-risk models.

The module helps users understand the performance of the trained machine learning models through metrics such as MAE, RMSE, R², accuracy, and ROC-AUC.

### 10.12 Logout Module

Provides a logout button that returns the user to the login screen.

The current login state is managed on the frontend.

## 11. Backend API Implementation

FastAPI is used to provide REST API endpoints for communication between the frontend, datasets, and machine learning models.

The main implemented endpoints include:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend welcome message |
| GET | `/health` | Backend health check |
| GET | `/api/products` | Retrieve product information |
| GET | `/api/inventory/batches` | Retrieve inventory batches |
| POST | `/api/risk/predict` | Predict expiry risk |
| POST | `/api/forecast/run` | Forecast product demand |
| GET | `/api/reports/waste` | Retrieve waste analysis |
| GET | `/api/models/metrics` | Retrieve model evaluation metrics |
| GET | `/api/recommendations/discounts` | Retrieve simulated discount scenarios |
| GET | `/api/sales/history` | Retrieve sales history |

The backend validates request data and returns JSON responses. HTTP exceptions are used to handle missing files, invalid inputs, and processing errors.

## 12. Database Design

The planned relational database is named `wastewise_db`.

The proposed database tables are:

1. **users** – Stores user account information.
2. **products** – Stores product details and pricing.
3. **inventory_batches** – Stores batch-level inventory and expiry information.
4. **inventory_movements** – Stores inventory movement records.
5. **daily_sales** – Stores daily product sales.
6. **waste_logs** – Stores waste records.
7. **predictions** – Stores machine learning prediction results.
8. **recommendations** – Stores generated recommendations.
9. **model_runs** – Stores model execution and performance information.

MySQL Server 8.0.46 has been verified using MySQL Workbench, and the `wastewise_db` database has been created. However, the creation of the application tables and the connection between FastAPI and MySQL remain to be completed and tested.

The current application continues to use CSV-based data access.

## 13. System Testing

The project has undergone backend API testing and frontend dashboard testing.

### 13.1 Backend Testing

The following endpoints have been tested through the FastAPI Swagger documentation interface:

-
