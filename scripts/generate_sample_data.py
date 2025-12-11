import os
import numpy as np
import pandas as pd


def make_telco(n=1000, out_path="data/telecom_churn.csv"):
    rng = np.random.default_rng(42)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gender = rng.choice(["Male", "Female"], size=n)
    senior = rng.choice([0, 1], size=n, p=[0.85, 0.15])
    partner = rng.choice(["Yes", "No"], size=n)
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.3, 0.7])
    tenure = rng.integers(0, 72, size=n)
    phones = rng.choice(["No", "Yes"], size=n, p=[0.05, 0.95])
    multiple = rng.choice(["No phone service", "No", "Yes"], size=n, p=[0.02, 0.6, 0.38])
    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.5, 0.15])
    online_sec = rng.choice(["No", "Yes", "No internet service"], size=n)
    online_backup = rng.choice(["No", "Yes", "No internet service"], size=n)
    device_prot = rng.choice(["No", "Yes", "No internet service"], size=n)
    tech_support = rng.choice(["No", "Yes", "No internet service"], size=n)
    streaming_tv = rng.choice(["No", "Yes", "No internet service"], size=n)
    streaming_movies = rng.choice(["No", "Yes", "No internet service"], size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.6, 0.2, 0.2])
    paperless = rng.choice(["Yes", "No"], size=n, p=[0.7, 0.3])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], size=n)
    monthly = np.round(rng.uniform(20, 120, size=n), 2)
    total = np.round(monthly * tenure + rng.normal(0, 20, size=n), 2)

    # churn probability higher for month-to-month, low tenure, higher monthly
    churn_prob = (
        0.3 * (contract == "Month-to-month").astype(float)
        + 0.4 * (tenure < 12).astype(float)
        + 0.002 * monthly
        + 0.05 * senior
    )
    churn_prob = np.clip(churn_prob, 0, 0.8)
    churn = rng.random(n) < churn_prob

    df = pd.DataFrame(
        {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phones,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_prot,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": np.where(churn, "Yes", "No"),
        }
    )
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    make_telco(1000)
