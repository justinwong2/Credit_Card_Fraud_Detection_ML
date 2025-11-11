# Credit Card Fraud Detection using PySpark & Machine Learning

A big data machine learning project for detecting fraudulent credit card transactions using distributed computing (Spark) and advanced feature engineering techniques.

**Task**: Binary classification to identify fraudulent transactions (1) vs legitimate transactions (0)

## Key Results

- **Best Model**: Cascade Classifier (XGBoost → Random Forest)
- Robust performance on highly imbalanced dataset
- Production-ready distributed system built on Apache Spark
- Comprehensive feature engineering with 8 Hidden Markov Model features

## Technical Approach

### 1. Distributed Big Data Processing

**Apache Spark (PySpark)**
- Distributed data processing for large-scale transaction data
- Spark MLlib for scalable machine learning pipelines
- Efficient handling of 3 datasets: Transactions, Cards, and Users
- Databricks platform for collaborative development

### 2. Advanced Feature Engineering

Engineered domain-specific features capturing behavioral patterns and anomalies:

**Hidden Markov Models (HMM)**
- 8 likelihood features from 4 separate HMM models:
  - User-based models (amount & time delta patterns)
  - Merchant-based models (amount & time delta patterns)
- Fraud vs. non-fraud sequence modeling
- Probabilistic scoring for transaction anomaly detection

**Geospatial Features**
- Distance from home calculation using latitude/longitude
- Travel speed between consecutive transactions
- Travel pattern analysis
- Integration with zip code data for location enrichment

**Behavioral Features**
- 7-day and 30-day rolling aggregates (transaction count, average amount)
- Transaction timing patterns using Von Mises distribution
- Unusual time detection for each user
- Swipe vs. online transaction patterns

**Card Features**
- Current amount to credit limit ratio
- Historical spending vs. credit limit analysis
- Credit utilization patterns
- Card expiry and tenure analysis

**Merchant Features**
- Unique merchants per user ratio
- MCC (Merchant Category Code) analysis
- Average transaction frequency by MCC
- Unique cards per MCC (merchant risk score)

### 3. Clustering Analysis

Implemented multiple K-Means and Bisecting K-Means clustering models for pattern discovery:

- **Transaction-based clustering**: Behavioral transaction patterns
- **User-based clustering**: Customer segmentation
- **Card-based clustering**: Card usage profiles
- **Merchant-based clustering**: Merchant risk categorization (analyzed top fraud MCCs)
- **Cross-feature clustering**: Multi-dimensional pattern detection

Evaluation via Silhouette scores, WSSSE, and PCA visualization

### 4. Class Imbalance Handling

**Hybrid Sampling Strategy**
- Random undersampling of majority class
- ADASYN (Adaptive Synthetic Sampling) for minority class
- Cardinality threshold analysis for categorical features
- StringIndexer and OneHotEncoding for categorical variables

### 5. Feature Selection

**Statistical Methods**
- Mutual Information scores for feature relevance
- Spearman correlation coefficient for numerical features
- Cramer's V for categorical feature correlation
- Systematic removal of redundant features

### 6. Machine Learning Pipeline

**Ensemble of Models Trained**
- XGBoost (SparkXGBClassifier)
- Random Forest
- Decision Tree
- Logistic Regression
- Multilayer Perceptron (MLP)

**Advanced Approach: Cascade Classifier**
- Layer 1: XGBoost for initial filtering
- Layer 2: Random Forest for final prediction
- Improved precision on imbalanced data

**Model Evaluation**
- Cross-validation with stratified folds
- Tested on both balanced and unbalanced test sets
- Metrics: Precision, Recall, F1-Score, AUC-ROC

```
Data Loading → Cleaning → Feature Engineering → HMM Features → Feature Selection →
Sampling → Model Training → Cascade Ensemble → Evaluation
```

## Tech Stack

**Big Data & Distributed Computing**
- Apache Spark (PySpark)
- Databricks (collaborative environment)
- Spark SQL (data manipulation)
- Spark MLlib (machine learning)

**Machine Learning**
- XGBoost (SparkXGBClassifier)
- scikit-learn (preprocessing, metrics, ADASYN)
- Hidden Markov Models (custom implementation)
- Clustering algorithms (K-Means, Bisecting K-Means)

**Data Processing & Analysis**
- pandas, numpy (data manipulation)
- scipy (statistical tests: chi-square, Chi2 contingency)
- imblearn (ADASYN oversampling)

**Visualization**
- matplotlib, seaborn
- PCA visualization for clusters

**Model Persistence**
- Spark PipelineModel (save/load)
- DBFS/Volumes for model storage
- pickle for Python objects

---

**Project**: BT4221 Credit Card Fraud Detection
