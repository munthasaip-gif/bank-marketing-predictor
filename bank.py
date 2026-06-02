import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'Age': [25, 35, 45, 30, 50, 40, 28, 60],
    'Balance': [1000, 2000, 3000, 1500, 4000, 2500, 1200, 5000],
    'Subscribed': [0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# Features and target
X = df[['Age', 'Balance']]
y = df['Subscribed']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, predictions))

# New customer prediction
new_customer = [[32, 2200]]
result = model.predict(new_customer)

if result[0] == 1:
    print("Customer is likely to subscribe.")
else:
    print("Customer is not likely to subscribe.")