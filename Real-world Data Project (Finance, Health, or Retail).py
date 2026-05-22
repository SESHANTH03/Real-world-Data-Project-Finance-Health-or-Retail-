import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
print("PROJECT STARTED")
wine = load_wine()
data = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)
data['target'] = wine.target
print("\nFIRST 5 ROWS")
print(data.head())
print("\nDATA INFORMATION")
print(data.info())
print("\nSTATISTICS")
print(data.describe())
print("\nMISSING VALUES")
print(data.isnull().sum())
plt.figure(figsize=(6,4))
plt.hist(data['alcohol'])
plt.title('Alcohol Distribution')
plt.xlabel('Alcohol')
plt.ylabel('Count')
plt.show()
plt.figure(figsize=(6,4))
plt.scatter(
    data['alcohol'],
    data['color_intensity']
)
plt.title('Alcohol vs Color Intensity')
plt.xlabel('Alcohol')
plt.ylabel('Color Intensity')
plt.show()
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=data)
plt.title('Wine Types Count')
plt.show()
plt.figure(figsize=(10,6))
correlation = data.corr()
sns.heatmap(correlation)
plt.title('Correlation Heatmap')
plt.show()
print("\nTRAINING MODEL")
X = data.drop('target', axis=1)
y = data['target']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("\nMODEL ACCURACY")
print(round(accuracy * 100, 2), "%")
sample = [
    [13.2, 2.7, 2.5, 18.0, 100.0, 2.8, 3.0, 0.3, 2.0, 5.0, 1.0, 3.0, 1000.0]
]
result = model.predict(sample)
print("\nSAMPLE PREDICTION")
print("Predicted Wine Type:", result[0])
print("\nFINAL CONCLUSION")
print("Data analysis completed successfully.")
print("Visualizations helped identify patterns in the dataset.")
print("Machine learning model predicted the wine type successfully.")
print("\nPROJECT COMPLETED SUCCESSFULLY")
