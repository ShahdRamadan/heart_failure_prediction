import pandas as pd

def predict_heart_failure(model, scaler, time, ejection_fraction, serum_creatinine, serum_sodium, age):
    input_df = pd.DataFrame({
        'time': [time],
        'ejection_fraction': [ejection_fraction],
        'serum_creatinine': [serum_creatinine],
        'serum_sodium': [serum_sodium],
        'age': [age]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        return f"Prediction result: The patient has heart failure\nProbability of heart failure: {proba:.2%}"
    else:
        return f"Prediction result: The patient does not have heart failure\nProbability of heart failure: {proba:.2%}"

