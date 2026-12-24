import math
import re
import secrets
import sqlite3
from contextlib import closing
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (Flask, abort, flash, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from model import FEATURES, MODEL_PATH, train

BASE = Path(__file__).resolve().parent
bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train()
model, names = bundle["model"], bundle["names"]
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
FIELDS = {"age": ("Age", 0, 120), "visits": ("Visits per year", 0, 100),
          "cost": ("Average consultation cost (₹)", 0, 10_000_000)}


def db(sql, values=()):
    with closing(sqlite3.connect(BASE / "db.sqlite")) as con, con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, values).fetchall()]


db("CREATE TABLE IF NOT EXISTS users "
   "(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT)")
db("CREATE TABLE IF NOT EXISTS patients (id INTEGER PRIMARY KEY, user_id INTEGER, "
   "name TEXT, age REAL, visits REAL, cost REAL, cluster INTEGER)")


@app.before_request
def csrf_protect():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "uid" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def my_patients():
    return db("SELECT * FROM patients WHERE user_id=? ORDER BY id DESC", (session["uid"],))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        user = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        if not (3 <= len(user) <= 30 and len(password) >= 8):
            flash("Username: 3-30 characters. Password: at least 8.")
        else:
            try:
                db("INSERT INTO users (username, password) VALUES (?, ?)",
                   (user, generate_password_hash(password)))
                flash("Registered. Please log in.")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username already taken.")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        rows = db("SELECT * FROM users WHERE username=?",
                  (request.form.get("username", "").strip().lower(),))
        if rows and check_password_hash(rows[0]["password"], request.form.get("password", "")):
            session.clear()
            session["uid"] = rows[0]["id"]
            return redirect(url_for("index"))
        flash("Wrong username or password.")
    return render_template("login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    q = request.args.get("q", "").strip()
    cluster = request.args.get("cluster", type=int)
    rows = [p for p in my_patients() if q.lower() in p["name"].lower()
            and (cluster is None or p["cluster"] == cluster)]
    pages = max(1, math.ceil(len(rows) / 5))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    return render_template("index.html", patients=rows[(page - 1) * 5: page * 5],
                           names=names, q=q, cluster=cluster, page=page, pages=pages)


@app.route("/add", methods=["GET", "POST"])
@app.route("/edit/<int:pid>", methods=["GET", "POST"])
@login_required
def form(pid=None):
    values = {}
    if pid is not None:
        values = next((p for p in my_patients() if p["id"] == pid), None) or abort(404)
    if request.method == "POST":
        values = request.form
        try:
            name = re.sub(r"[<>&]", "", request.form.get("name", "")).strip()[:60]
            if not name:
                raise ValueError("Enter the patient name.")
            numbers = []
            for key, (label, low, high) in FIELDS.items():
                number = float(request.form.get(key, ""))
                if not low <= number <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                numbers.append(number)
            label = int(model.predict(pd.DataFrame([numbers], columns=FEATURES))[0])
            if pid is None:
                db("INSERT INTO patients (name, age, visits, cost, cluster, user_id) "
                   "VALUES (?,?,?,?,?,?)", [name, *numbers, label, session["uid"]])
            else:
                db("UPDATE patients SET name=?, age=?, visits=?, cost=?, cluster=? "
                   "WHERE id=? AND user_id=?", [name, *numbers, label, pid, session["uid"]])
            flash(f"Saved to {names[label]}")
            return redirect(url_for("index"))
        except ValueError as error:
            flash(str(error))
    return render_template("form.html", v=values, fields=FIELDS)


@app.post("/delete/<int:pid>")
@login_required
def delete(pid):
    db("DELETE FROM patients WHERE id=? AND user_id=?", (pid, session["uid"]))
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    patients = my_patients()
    stats = []
    for i, name in names.items():
        group = [p for p in patients if p["cluster"] == i]
        averages = [sum(p[f] for p in group) / len(group) if group else 0 for f in FEATURES]
        stats.append({"name": name, "count": len(group), "avg": averages})
    return render_template("dashboard.html", stats=stats, patients=patients,
                           bundle=bundle, names=list(names.values()))


def answer(question, p):
    q = question.lower()
    if any(w in q for w in ("diagnos", "disease", "treatment", "medicine", "symptom")):
        return "I can't give medical advice. Please speak to a qualified doctor."
    if "mean" in q:
        return "\n".join(f"{names[i]}: average age {c[0]:.0f}, {c[1]:.0f} visits, ₹{c[2]:,.0f}"
                         for i, c in enumerate(bundle["centres"]))
    if not p:
        return "Select a patient, or ask what each cluster means."
    if "why" in q:
        centre = bundle["centres"][p["cluster"]]
        lines = [f"{FIELDS[f][0]}: {p[f]:g} (cluster average {centre[i]:,.0f})"
                 for i, f in enumerate(FEATURES)]
        return (f"{p['name']} is closest to the centre of {names[p['cluster']]}, "
                "using all three scaled values.\n" + "\n".join(lines))
    if "which" in q or "cluster" in q:
        return f"{p['name']} is in {names[p['cluster']]}."
    return "Ask which cluster a patient is in, why, or what each cluster means."


@app.route("/chat", methods=["GET", "POST"])
@login_required
def chat():
    patients = my_patients()
    selected = request.form.get("patient", type=int)
    question = request.form.get("question", "")[:200]
    patient = next((p for p in patients if p["id"] == selected), None)
    reply = answer(question, patient) if request.method == "POST" else None
    return render_template("chat.html", patients=patients, selected=selected,
                           question=question, reply=reply)


if __name__ == "__main__":
    app.run()