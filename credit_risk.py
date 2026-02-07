import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("german.data", sep=' ', header=None)

df.columns = [
    "Status","Duration","CreditHistory","Purpose",
    "CreditAmount","Savings","Employment","InstallmentRate",
    "PersonalStatus","OtherDebtors","ResidenceSince",
    "Property","Age","OtherInstallmentPlans","Housing",
    "ExistingCredits","Job","Dependents","Telephone",
    "ForeignWorker","Risk"
]

print("Dataset Loaded ✅")

# Use only 4 features
df = df[["Age","CreditAmount","Duration","Employment","Risk"]]

# Encode Employment
df["Employment"] = df["Employment"].astype("category").cat.codes

# Split
X = df.drop("Risk", axis=1)
y = df["Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model Trained ✅")

# Save model
joblib.dump(model, "credit_risk_model.pkl")

print("New Model Saved ✅")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset

df = pd.read_csv("german.data", sep=' ', header=None)

# Column names

df.columns = [
"Status","Duration","CreditHistory","Purpose",
"CreditAmount","Savings","Employment","InstallmentRate",
"PersonalStatus","OtherDebtors","ResidenceSince",
"Property","Age","OtherInstallmentPlans","Housing",
"ExistingCredits","Job","Dependents","Telephone",
"ForeignWorker","Risk"
]

print("Dataset Loaded ✅")

# Use only selected features (4)

df = df[["Age","CreditAmount","Duration","Employment","Risk"]]

# Encode categorical column

df["Employment"] = df["Employment"].astype("category").cat.codes

print("Encoding Done ✅")

# Split data

X = df.drop("Risk", axis=1)
y = df["Risk"]

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

print("Train Test Split Done ✅")

# Train model

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model Trained ✅")

# Save model file

joblib.dump(model, "credit_risk_model.pkl")

print("Model File Created Successfully ✅")
