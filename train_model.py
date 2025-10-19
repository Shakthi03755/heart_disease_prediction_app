import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
import os


data = pd.read_csv(r"c:\Users\SAI HP\Downloads\heart-disease.csv")

selected_features = ["age", "sex", "cp", "trestbps", "restecg", "thalach", "exang"]
X = data[selected_features]
y = data["target"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


os.makedirs("model", exist_ok=True)

with open("model/heart_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved using 7 features.")
