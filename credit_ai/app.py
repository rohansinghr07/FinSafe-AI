from flask import Flask, render_template, request
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import joblib
import pandas as pd

app = Flask(__name__)

# DATABASE CONFIG
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///credit.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# DATABASE MODEL
class Application(db.Model):
    __tablename__ = "applications"

    id = db.Column(db.Integer, primary_key=True)

    age = db.Column(db.Integer)
    job = db.Column(db.Integer)
    credit_amount = db.Column(db.Float)
    duration = db.Column(db.Float)

    sex = db.Column(db.String(50))
    housing = db.Column(db.String(50))
    saving_accounts = db.Column(db.String(50))
    checking_account = db.Column(db.String(50))
    purpose = db.Column(db.String(100))

    probability = db.Column(db.Float)
    risk = db.Column(db.String(50))
    decision = db.Column(db.String(50))

    created_at = db.Column(db.DateTime, default=datetime.utcnow)


with app.app_context():
    db.create_all()

# LOAD ML MODEL
model = joblib.load("model.pkl")
print("Model Loaded:", type(model))

# ROUTES
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/apply")
def apply():
    return render_template("apply.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = pd.DataFrame([{
            "Age": float(request.form["Age"]),
            "Job": float(request.form["Job"]),
            "Credit amount": float(request.form["Credit amount"]),
            "Duration": float(request.form["Duration"]),
            "Sex": request.form["Sex"],
            "Housing": request.form["Housing"],
            "Saving accounts": request.form["Saving accounts"],
            "Checking account": request.form["Checking account"],
            "Purpose": request.form["Purpose"]
        }])

        probability = model.predict_proba(input_data)[0][1]

        # Risk Classification
        if probability < 2:
            risk = "Low Risk"
            decision = "Approved"
            color = "success"
        elif probability < 4:
            risk = "Medium Risk"
            decision = "Review"
            color = "warning"
        else:
            risk = "High Risk"
            decision = "Rejected"
            color = "danger"

        new_app = Application(
            age=int(request.form["Age"]),
            job=int(request.form["Job"]),
            credit_amount=float(request.form["Credit amount"]),
            duration=float(request.form["Duration"]),
            sex=request.form["Sex"],
            housing=request.form["Housing"],
            saving_accounts=request.form["Saving accounts"],
            checking_account=request.form["Checking account"],
            purpose=request.form["Purpose"],
            probability=probability,
            risk=risk,
            decision=decision
        )

        db.session.add(new_app)
        db.session.commit()

        explanation = [
            f"Predicted default probability: {round(probability*100,2)}%",
            f"Risk category assigned: {risk}",
            "Decision based on trained Logistic Regression model"
        ]

        return render_template(
            "result.html",
            probability=round(probability * 100, 2),
            risk=risk,
            decision=decision,
            color=color,
            explanation=explanation
        )

    except Exception as e:
        return f"Error occurred: {str(e)}"


@app.route("/dashboard")
def dashboard():

    total_apps = Application.query.count()

    approved = Application.query.filter_by(decision="Approved").count()
    rejected = Application.query.filter_by(decision="Rejected").count()

    avg_prob = db.session.query(db.func.avg(Application.probability)).scalar()

    approval_rate = round((approved / total_apps) * 100, 2) if total_apps else 0
    avg_default_prob = round(avg_prob * 100, 2) if avg_prob else 0

    low_risk = Application.query.filter_by(risk="Low Risk").count()
    medium_risk = Application.query.filter_by(risk="Medium Risk").count()
    high_risk = Application.query.filter_by(risk="High Risk").count()

    risk_data = [low_risk, medium_risk, high_risk]

    male_total = Application.query.filter_by(sex="male").count()
    female_total = Application.query.filter_by(sex="female").count()

    male_approved = Application.query.filter_by(sex="male", decision="Approved").count()
    female_approved = Application.query.filter_by(sex="female", decision="Approved").count()

    male_rate = round((male_approved / male_total) * 100, 2) if male_total else 0
    female_rate = round((female_approved / female_total) * 100, 2) if female_total else 0

    fairness_gap = abs(male_rate - female_rate)

    recent_apps = Application.query.order_by(Application.created_at.desc()).limit(5).all()

    return render_template(
        "dashboard.html",
        total_apps=total_apps,
        approval_rate=approval_rate,
        avg_default_prob=avg_default_prob,
        approved=approved,
        rejected=rejected,
        low_risk=low_risk,
        medium_risk=medium_risk,
        high_risk=high_risk,
        risk_data=risk_data,  
        male_rate=male_rate,
        female_rate=female_rate,
        fairness_gap=fairness_gap,
        recent_apps=recent_apps
    )


if __name__ == "__main__":
    app.run()