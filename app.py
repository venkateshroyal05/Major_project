from flask import Flask, render_template, request
from preprocessing import load_data
from model import create_model

app = Flask(__name__)

# Train model once when server starts
X_train, X_test, y_train, y_test, features = load_data()

model = create_model()
model.fit(X_train, y_train)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    credit = float(request.form["credit"])
    geography = int(request.form["geography"])
    gender = int(request.form["gender"])
    age = float(request.form["age"])
    tenure = float(request.form["tenure"])
    balance = float(request.form["balance"])
    products = float(request.form["products"])
    card = float(request.form["card"])
    active = float(request.form["active"])
    salary = float(request.form["salary"])

    data = [[credit, geography, gender, age, tenure, balance,
             products, card, active, salary]]

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "Customer Likely to Churn"
    else:
        result = "Customer Will Stay"

    # -------------------------
    # ADD THIS (BEST MODEL INFO)
    # -------------------------
    best_model = "XGBoost"
    best_accuracy = 86.6

    return render_template(
        "result.html",
        prediction=result,
        probability=round(probability * 100, 2),
        best_model=best_model,
        best_accuracy=best_accuracy
    )


if __name__ == "__main__":
    app.run(debug=True)