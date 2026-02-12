
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = {
    "fever": [1,1,0,0,1,0,1,0],
    "cough": [1,0,1,0,1,1,0,0],
    "headache": [1,0,1,0,1,0,1,0],
    "fatigue": [1,1,0,0,1,0,1,0],
    "disease": [
        "Flu",
        "Flu",
        "Cold",
        "Healthy",
        "Flu",
        "Cold",
        "Flu",
        "Healthy"
    ]
}

df = pd.DataFrame(data)

X = df[["fever", "cough", "headache", "fatigue"]]
y = df["disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nEnter symptoms (1 = Yes, 0 = No)")

while True:
    try:
        fever = int(input("Fever (1/0): "))
        cough = int(input("Cough (1/0): "))
        headache = int(input("Headache (1/0): "))
        fatigue = int(input("Fatigue (1/0): "))

        user_data = [[fever, cough, headache, fatigue]]
        result = model.predict(user_data)

        print("\nPredicted Disease:", result[0])

        print("\n⚠ Disclaimer:")
        print("This system is for educational purposes only.")
        print("It does not replace professional medical advice.")

        break

    except:
        print("Invalid input. Please enter 1 or 0.")
