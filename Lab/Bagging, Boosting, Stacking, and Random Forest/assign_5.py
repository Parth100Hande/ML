# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load Dataset
df = pd.read_csv("magic.csv")

# Remove missing values
df = df.dropna()

print(df.head())

print(df.info())

# =========================================================
# PREPROCESSING
# =========================================================

# Features and Target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================================================
# BAGGING CLASSIFIER
# =========================================================

from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

bag_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    random_state=42
)

bag_model.fit(X_train, y_train)

y_pred_bag = bag_model.predict(X_test)

bag_acc = accuracy_score(y_test, y_pred_bag)

print("Bagging Accuracy:", bag_acc)

# =========================================================
# ADABOOST CLASSIFIER
# =========================================================

from sklearn.ensemble import AdaBoostClassifier

boost_model = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

boost_model.fit(X_train, y_train)

y_pred_boost = boost_model.predict(X_test)

boost_acc = accuracy_score(y_test, y_pred_boost)

print("Boosting Accuracy:", boost_acc)

# =========================================================
# STACKING CLASSIFIER
# =========================================================

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

estimators = [
    ('knn', KNeighborsClassifier()),
    ('dt', DecisionTreeClassifier())
]

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression()
)

stack_model.fit(X_train, y_train)

y_pred_stack = stack_model.predict(X_test)

stack_acc = accuracy_score(y_test, y_pred_stack)

print("Stacking Accuracy:", stack_acc)

# =========================================================
# RANDOM FOREST CLASSIFIER
# =========================================================

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, y_pred_rf)

print("Random Forest Accuracy:", rf_acc)

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6,5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# =========================================================
# ACCURACY COMPARISON
# =========================================================

algorithms = [
    'Bagging',
    'Boosting',
    'Stacking',
    'Random Forest'
]

accuracy = [
    bag_acc,
    boost_acc,
    stack_acc,
    rf_acc
]

plt.figure(figsize=(10,6))

plt.bar(algorithms, accuracy)

plt.xlabel("Algorithms")
plt.ylabel("Accuracy")

plt.title("Ensemble Learning Accuracy Comparison")

plt.show()

---------------------
correlatioin heatmap
---------------------

plt.figure(figsize=(12,8))

sns.heatmap(df.corr(), cmap='coolwarm')

plt.title("Feature Correlation Heatmap")

plt.show()