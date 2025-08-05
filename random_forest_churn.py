import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load data
df = pd.read_csv("churn_80.csv")

# Step 2: Optional - handle missing values
df.dropna(inplace=True)

# Step 3: Encode categorical variables (if any)
df_encoded = pd.get_dummies(df, drop_first=True)

# Step 4: Split features and target
X = df_encoded.drop('Churn_Yes', axis=1) if 'Churn_Yes' in df_encoded.columns else df_encoded.iloc[:, :-1]
y = df_encoded['Churn_Yes'] if 'Churn_Yes' in df_encoded.columns else df_encoded.iloc[:, -1]

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train Random Forest model
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)

# Step 7: Evaluate model
y_pred = rf.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Cross-validation accuracy
scores = cross_val_score(rf, X, y, cv=5)
print(f"\nCross-validated Accuracy Scores: {scores}")
print(f"Average Accuracy: {scores.mean():.4f}")

# Step 9: Feature Importance
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices][:15], y=features[indices][:15])
plt.title('Top 15 Feature Importances - Random Forest')
plt.tight_layout()
plt.show()
