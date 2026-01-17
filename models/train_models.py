import joblib
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Generate dummy dataset
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=5, n_redundant=2, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model A: Default Logistic Regression
model_a = LogisticRegression(random_state=42)
model_a.fit(X_train, y_train)
pred_a = model_a.predict(X_test)
acc_a = accuracy_score(y_test, pred_a)
print(f"Model A accuracy: {acc_a}")

# Model B: Logistic Regression with different regularization
model_b = LogisticRegression(C=0.1, random_state=42)
model_b.fit(X_train, y_train)
pred_b = model_b.predict(X_test)
acc_b = accuracy_score(y_test, pred_b)
print(f"Model B accuracy: {acc_b}")

# Save models
joblib.dump(model_a, "model_A.pkl")
joblib.dump(model_b, "model_B.pkl")
print("Models saved as model_A.pkl and model_B.pkl")
