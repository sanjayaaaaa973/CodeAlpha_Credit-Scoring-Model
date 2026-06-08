from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

df = pd.read_excel("credit_scoring_dataset_2000.xlsx")

df["DebtToIncomeRatio"] = df["Debt"] / df["Income"]
df["LoanToIncomeRatio"] = df["LoanAmount"] / df["Income"]

X = df.drop("Creditworthy", axis=1)
y = df["Creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

@app.route("/")
def home():

    total = len(df)
    approved = int(df["Creditworthy"].sum())
    rejected = total - approved

    return render_template(
        "index.html",
        total=total,
        approved=approved,
        rejected=rejected
    )

@app.route("/predict", methods=["POST"])
def predict():

    income = float(request.form["income"])
    age = float(request.form["age"])
    loan = float(request.form["loan"])
    debt = float(request.form["debt"])
    credit = int(request.form["credit"])
    payment = int(request.form["payment"])
    employment = float(request.form["employment"])

    debt_ratio = debt / income
    loan_ratio = loan / income

    sample = [[
        income,
        age,
        loan,
        debt,
        credit,
        payment,
        employment,
        debt_ratio,
        loan_ratio
    ]]

    sample = scaler.transform(sample)

    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0][1]

    result = "Approved" if pred == 1 else "Rejected"

    return render_template(
        "index.html",
        result=result,
        probability=round(prob * 100, 2),
        total=len(df),
        approved=int(df["Creditworthy"].sum()),
        rejected=len(df)-int(df["Creditworthy"].sum())
    )

if __name__ == "__main__":
    app.run(debug=True)