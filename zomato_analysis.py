# =====================================================
# ZOMATO RESTAURANT ANALYSIS PROJECT
# =====================================================

# ============================
# IMPORT LIBRARIES
# ============================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MaxAbsScaler

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from sklearn.linear_model import (
    LinearRegression,
    RidgeCV,
    LassoCV,
    ElasticNetCV
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    r2_score
)

import warnings
warnings.filterwarnings("ignore")


# ============================
# LOAD DATASET
# ============================

data = pd.read_csv("zomato.csv")

print("Dataset Loaded Successfully!")
print("\nFirst 5 Rows:\n")
print(data.head())


# ============================
# DATA INFORMATION
# ============================

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nMissing Values:")
print(data.isnull().sum())


# ============================
# CLEAN BINARY COLUMNS
# ============================

def clean_binary_columns(value):

    if value == "Yes":
        return 1

    elif value == "No":
        return 0

    else:
        return np.nan


data['online_order'] = data['online_order'].apply(
    clean_binary_columns
)

data['book_table'] = data['book_table'].apply(
    clean_binary_columns
)


# ============================
# CLEAN RATE COLUMN
# ============================

data['rate'] = data['rate'].astype(str)

data['rate'] = data['rate'].str.replace('/5', '')

data['rate'] = pd.to_numeric(
    data['rate'],
    errors='coerce'
)


# ============================
# CLEAN VOTES COLUMN
# ============================

data['votes'] = pd.to_numeric(
    data['votes'],
    errors='coerce'
)


# ============================
# CLEAN COST COLUMN
# ============================

data['approx_cost(for two people)'] = (
    data['approx_cost(for two people)']
    .astype(str)
    .str.replace(',', '')
)

data['approx_cost(for two people)'] = pd.to_numeric(
    data['approx_cost(for two people)'],
    errors='coerce'
)


# ============================
# REMOVE MISSING VALUES
# ============================

data = data.dropna()

print("\nAfter Cleaning:")
print(data.isnull().sum())


# ============================
# BASIC STATISTICS
# ============================

print("\nStatistical Summary:\n")
print(data.describe())


# ============================
# TOP RESTAURANTS BY VOTES
# ============================

top_restaurants = data.sort_values(
    by='votes',
    ascending=False
).head(10)

print("\nTop Restaurants by Votes:\n")
print(top_restaurants[['name', 'votes']])


# ============================
# HIGHEST RATED RESTAURANTS
# ============================

top_rated = data.sort_values(
    by='rate',
    ascending=False
).head(10)

print("\nTop Rated Restaurants:\n")
print(top_rated[['name', 'rate']])


# ============================
# VISUALIZATION - REST TYPES
# ============================

plt.figure(figsize=(10, 6))

sns.countplot(
    y=data['rest_type'],
    order=data['rest_type'].value_counts().index
)

plt.title("Restaurant Types Count")
plt.xlabel("Count")
plt.ylabel("Restaurant Type")

plt.show()


# ============================
# VISUALIZATION - ONLINE ORDER
# ============================

plt.figure(figsize=(6, 4))

sns.countplot(
    x=data['online_order']
)

plt.title("Online Order Availability")

plt.show()


# ============================
# VISUALIZATION - RATING
# ============================

plt.figure(figsize=(8, 5))

sns.histplot(
    data['rate'],
    bins=10,
    kde=True
)

plt.title("Restaurant Ratings Distribution")

plt.xlabel("Ratings")

plt.show()


# ============================
# FEATURE SELECTION
# ============================

features = data[[
    'online_order',
    'book_table',
    'votes',
    'approx_cost(for two people)'
]]

target = data['rate']


# ============================
# FEATURE SCALING
# ============================

scaler = MaxAbsScaler()

scaled_features = scaler.fit_transform(features)


# ============================
# TRAIN TEST SPLIT
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    scaled_features,
    target,
    test_size=0.2,
    random_state=42
)


# ============================
# LINEAR REGRESSION
# ============================

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

print("\nLinear Regression Results")

print("R2 Score:",
      r2_score(y_test, lr_pred))

print("MSE:",
      mean_squared_error(y_test, lr_pred))


# ============================
# RIDGE REGRESSION
# ============================

ridge_model = RidgeCV()

ridge_model.fit(X_train, y_train)

ridge_pred = ridge_model.predict(X_test)

print("\nRidge Regression Results")

print("R2 Score:",
      r2_score(y_test, ridge_pred))


# ============================
# LASSO REGRESSION
# ============================

lasso_model = LassoCV()

lasso_model.fit(X_train, y_train)

lasso_pred = lasso_model.predict(X_test)

print("\nLasso Regression Results")

print("R2 Score:",
      r2_score(y_test, lasso_pred))


# ============================
# ELASTIC NET
# ============================

elastic_model = ElasticNetCV()

elastic_model.fit(X_train, y_train)

elastic_pred = elastic_model.predict(X_test)

print("\nElastic Net Results")

print("R2 Score:",
      r2_score(y_test, elastic_pred))


# ============================
# RANDOM FOREST REGRESSOR
# ============================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Regressor Results")

print("R2 Score:",
      r2_score(y_test, rf_pred))


# ============================
# GRADIENT BOOSTING
# ============================

gb_model = GradientBoostingRegressor()

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

print("\nGradient Boosting Results")

print("R2 Score:",
      r2_score(y_test, gb_pred))


# ============================
# KMEANS CLUSTERING
# ============================

kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

clusters = kmeans.fit_predict(
    scaled_features
)

data['cluster'] = clusters

print("\nCluster Counts:\n")
print(data['cluster'].value_counts())


# ============================
# TSNE VISUALIZATION
# ============================

tsne = TSNE(
    n_components=2,
    random_state=42
)

tsne_result = tsne.fit_transform(
    scaled_features
)

plt.figure(figsize=(8, 6))

plt.scatter(
    tsne_result[:, 0],
    tsne_result[:, 1],
    c=clusters
)

plt.title("Restaurant Clusters using t-SNE")

plt.show()


# ============================
# SAVE CLEANED DATA
# ============================

data.to_csv(
    "cleaned_zomato.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# ============================
# PROJECT COMPLETED
# ============================

print("\nZomato Restaurant Analysis Completed Successfully!")