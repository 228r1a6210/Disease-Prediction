# Disease Prediction System Using Machine Learning (No CSV Required)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------
# 1. Creating a small built-in dataset directly in Python
# ----------------------------------------------------------

data = {
    "fever":    [1,0,1,1,0,1,0,0,1,0],
    "cough":    [1,1,0,1,0,1,1,0,0,0],
    "fatigue":  [1,0,1,1,0,0,1,0,1,0],
    "headache": [1,0,1,0,0,1,0,1,0,0],
    "disease": [
        "Flu", "Allergy", "Flu", "Covid", "Allergy",
        "Covid", "Cold", "Cold", "Flu", "Allergy"
    ]
}

df = pd.DataFrame(data)

# Encode disease labels
label = LabelEncoder()
df["disease"] = label.fit_transform(df["disease"])

X = df.drop("disease", axis=1)
y = df["disease"]

# ----------------------------------------------------------
# 2. Split dataset
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------
# 3. Train Model
# ----------------------------------------------------------

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model trained successfully!")

# ----------------------------------------------------------
# 4. Check accuracy
# ----------------------------------------------------------

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# ----------------------------------------------------------
# 5. Function to predict new user's symptoms
# ----------------------------------------------------------

def predict_disease(fever, cough, fatigue, headache):
    input_data = pd.DataFrame([[fever, cough, fatigue, headache]], 
                              columns=["fever", "cough", "fatigue", "headache"])
    prediction = model.predict(input_data)[0]
    disease_name = label.inverse_transform([prediction])[0]
    return disease_name

# ----------------------------------------------------------
# 6. User Input
# ----------------------------------------------------------

print("\nEnter your symptoms (1 for Yes, 0 for No):")
fever = int(input("Fever (1/0): "))
cough = int(input("Cough (1/0): "))
fatigue = int(input("Fatigue (1/0): "))
headache = int(input("Headache (1/0): "))

result = predict_disease(fever, cough, fatigue, headache)
print("\nPredicted Disease:", result)
