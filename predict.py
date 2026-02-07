import joblib
import pandas as pd

# load model
model = joblib.load("credit_risk_model.pkl")

# feature names (training सारखे)
cols = [f'V{i}' for i in range(1,21)]   # ← 20 features

# sample input
data = [[1,24,2,1,5000,3,4,2,1,2,
         3,1,2,1,1,2,1,1,1,1]]

sample = pd.DataFrame(data, columns=cols)

# prediction
pred = model.predict(sample)

if pred[0] == 1:
    print("High Credit Risk ❌")
else:
    print("Low Credit Risk ✅")
joblib.dump((rf, X.columns), "credit_risk_model.pkl")
model, cols = joblib.load("credit_risk_model.pkl")
