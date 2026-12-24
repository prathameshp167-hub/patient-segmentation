# Patient Segmentation System

A Flask web application that groups patients into segments using K-Means clustering.

> **Disclaimer:** This is a demonstration only. Use made-up patient data. It does not
> give medical advice or diagnoses.

## Screenshots

### Home Page
![Home page](assets/home.png)

### Dashboard
![Dashboard](assets/dashboard.png)

### Chatbot
![Chatbot](assets/chatbot.png)

## Features

- User registration, login and logout with hashed passwords
- Add, view, edit and delete your own patient records
- Automatic cluster assignment when a record is saved
- Search by name, filter by cluster, and pagination
- Interactive 3D cluster plot with centroids, hover details and zoom
- Elbow method and silhouette score chart
- Rule-based chatbot that explains the clusters
- CSRF protection, input validation and parameterized SQL queries

## Tech Stack

Python, Flask, Bootstrap 5, SQLite, scikit-learn, pandas, NumPy, joblib, Plotly.js

## Input Features

| Input | Range |
|---|---|
| Patient name | Up to 60 characters |
| Age | 0 to 120 |
| Visits per year | 0 to 100 |
| Average consultation cost (₹) | 0 to 1,00,00,000 |

## Project Structure

```text
project3/
├── assets/
│   ├── home.png
│   ├── dashboard.png
│   └── chatbot.png
├── templates/
│   ├── base.html
│   ├── register.html
│   ├── login.html
│   ├── index.html
│   ├── form.html
│   ├── dashboard.html
│   └── chat.html
├── app.py
├── model.py
├── model.pkl      (generated)
├── db.sqlite      (generated)
└── README.md
```

## Installation and Usage

```bash
pip install flask pandas numpy scikit-learn joblib
python app.py
```

Open the address printed in the terminal (usually http://127.0.0.1:8000) and register
an account. The model trains on the first run.

## Machine Learning Model

- Algorithm: K-Means clustering with standard scaling
- Data: 1,000 synthetic patient records
- Number of clusters: chosen by the highest silhouette score from K = 2 to 8
- Reported values: centroids and WCSS

## Chatbot Examples

- "Which cluster is this patient in?"
- "Why is this patient in this cluster?"
- "What does each cluster mean?"

## Limitations

- The data is synthetic and does not reflect real patients.
- Cluster names are simple comparisons with the overall averages.
- The chatbot follows fixed rules.
- Bootstrap and Plotly need an internet connection.