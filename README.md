# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter Notebook

## Algorithm:
1. Import the required Python libraries and load the Employee dataset.
2. Separate the input features and target variable.
3. Split the dataset into training and testing sets.
4. Create and train the Decision Tree Classifier model.
5. Predict employee churn and calculate the model accuracy.
6. Visualize the decision tree using a tree plot.

## Program:

```python
# Program to implement the Decision Tree Classifier Model
# for Predicting Employee Churn.

# Developed by: Hema Ashvitha K
# RegisterNumber: 212224020015

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
from google.colab import files

# Upload the Employee dataset
uploaded = files.upload()

data = pd.read_csv("Employee.csv")

# Separate input and output variables
X = data.drop("left", axis=1)
y = data["left"]

# Convert categorical variables into numerical values
X = pd.get_dummies(X, drop_first=True)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Decision Tree Classifier
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Predict employee churn
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Decision Tree Classifier - Employee Churn Prediction")
print("Accuracy:", accuracy * 100, "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize the Decision Tree
plt.figure(figsize=(24, 12))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Stayed", "Left"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Classifier - Employee Churn Prediction")
plt.show()
```

## Output:
<img width="830" height="753" alt="image" src="https://github.com/user-attachments/assets/b3b561e5-a613-435f-b246-bb70424d9c32" />
<img width="5640" height="2895" alt="sam (1)" src="https://github.com/user-attachments/assets/7957c637-489a-48f4-a13b-24777d26d6da" />


## Result:

Thus the program to implement the Decision Tree Classifier Model for Predicting Employee Churn is written and verified using Python programming.
