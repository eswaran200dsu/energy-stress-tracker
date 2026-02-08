from flask import Flask, render_template, request, redirect, session, send_file
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression
import numpy as np
from fpdf import FPDF

app = Flask(__name__)
app.secret_key = "supersecret"

DATA_FILE = "energy_data.csv"
USER_FILE = "users.csv"
GRAPH_FOLDER = "static/graphs"
os.makedirs(GRAPH_FOLDER, exist_ok=True)

# ---------------- LOAD DATA ----------------
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Energy_Burden_%"] = (df["Cost_USD"] / df["Daily_Budget"]) * 100
    df["Stress_Level"] = pd.cut(df["Stress_Score"], bins=[0,3,6,10], labels=["Low","Medium","High"])
    return df

# ---------------- LOAD USERS ----------------
def load_users():
    if os.path.exists(USER_FILE):
        return pd.read_csv(USER_FILE).set_index("username")["password"].to_dict()
    return {}

def save_user(username, password):
    df = pd.DataFrame([[username, password]], columns=["username","password"])
    if os.path.exists(USER_FILE):
        df.to_csv(USER_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(USER_FILE, index=False)

# ---------------- ML PREDICTION ----------------
def predict_stress(df):
    df = df.sort_values("Date")
    df["Day"] = np.arange(len(df))
    model = LinearRegression()
    model.fit(df[["Day"]], df["Stress_Score"])
    future = model.predict([[len(df)+1]])
    return round(float(future[0]), 2)

# ---------------- GENERATE CHARTS ----------------
def generate_charts(df):
    plt.figure()
    df.groupby("Date")["Usage_kWh"].mean().plot()
    plt.title("Daily Usage Trend")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/usage.png")
    plt.close()

    plt.figure()
    df.groupby("Date")["Energy_Burden_%"].mean().plot(kind="bar")
    plt.title("Energy Cost Burden %")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/burden.png")
    plt.close()

    plt.figure()
    df["Stress_Level"].value_counts().plot.pie(autopct="%1.1f%%")
    plt.title("Stress Level Distribution")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{GRAPH_FOLDER}/stress.png")
    plt.close()

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET","POST"])
def login():
    users = load_users()
    if request.method == "POST":
        u = request.form["username"]
        p = request.form["password"]
        if u in users and users[u] == p:
            session["user"] = u
            return redirect("/dashboard")
        else:
            return render_template("login.html", error="Invalid username or password")
    return render_template("login.html")

# ---------------- SIGNUP ----------------
@app.route("/signup", methods=["GET","POST"])
def signup():
    users = load_users()
    if request.method == "POST":
        u = request.form["username"]
        p = request.form["password"]
        if u in users:
            return render_template("signup.html", error="Username already exists")
        save_user(u, p)
        return redirect("/")
    return render_template("signup.html")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    df = load_data()

    generate_charts(df)

    prediction = predict_stress(df)

    df_last = df.tail(7)

    labels = df_last["Date"].astype(str).tolist()
    usage = df_last["Usage_kWh"].tolist()
    cost = df_last["Cost_USD"].tolist()

    stress_counts = df["Stress_Level"].value_counts()
    stress = [
        int(stress_counts.get("Low", 0)),
        int(stress_counts.get("Medium", 0)),
        int(stress_counts.get("High", 0))
    ]

    return render_template(
        "dashboard.html",
        prediction=prediction,
        records=df.tail(15).to_dict(orient="records"),
        labels=labels,
        usage=usage,
        cost=cost,
        stress=stress
    )

# ---------------- PDF ----------------
@app.route("/download_report")
def download_report():
    df = load_data()
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200,10,"Energy Stress Report", ln=True, align="C")
    pdf.cell(200,10,f"Average Usage: {round(df['Usage_kWh'].mean(),2)} kWh", ln=True)
    pdf.cell(200,10,f"Average Cost: ${round(df['Cost_USD'].mean(),2)}", ln=True)
    path = "report.pdf"
    pdf.output(path)
    return send_file(path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
