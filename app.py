import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import json
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# LOGIN / SIGNUP SYSTEM
# =========================================================

USER_FILE = "users.json"

# Create users.json if not exists
if not os.path.exists(USER_FILE):

    with open(USER_FILE, "w") as f:

        json.dump({}, f)

# Load Users
def load_users():

    with open(USER_FILE, "r") as f:

        return json.load(f)

# Save Users
def save_users(users):

    with open(USER_FILE, "w") as f:

        json.dump(users, f)

# Session State
if "logged_in" not in st.session_state:

    st.session_state.logged_in = False

if "username" not in st.session_state:

    st.session_state.username = ""

users = load_users()

# =========================================================
# AUTH SECTION
# =========================================================

auth_option = st.sidebar.selectbox(
    "🔐 Authentication",
    ["Login", "Signup"]
)

if not st.session_state.logged_in:

    # =====================================================
    # SIGNUP
    # =====================================================

    if auth_option == "Signup":

        st.title("📝 Create Account")

        new_user = st.text_input(
            "👤 Username"
        )

        new_pass = st.text_input(
            "🔑 Password",
            type="password"
        )

        confirm_pass = st.text_input(
            "🔒 Confirm Password",
            type="password"
        )

        if st.button("✅ Signup"):

            if new_user == "" or new_pass == "":

                st.warning(
                    "⚠ Fill all fields"
                )

            elif new_user in users:

                st.error(
                    "❌ Username already exists"
                )

            elif new_pass != confirm_pass:

                st.error(
                    "❌ Passwords do not match"
                )

            else:

                users[new_user] = new_pass

                save_users(users)

                st.success(
                    "🎉 Account Created Successfully"
                )

    # =====================================================
    # LOGIN
    # =====================================================

    else:

        st.title("🔑 Login")

        username = st.text_input(
            "👤 Username"
        )

        password = st.text_input(
            "🔒 Password",
            type="password"
        )

        if st.button("🚀 Login"):

            if username in users and users[username] == password:

                st.session_state.logged_in = True

                st.session_state.username = username

                st.success(
                    f"Welcome {username} 🎉"
                )

                st.rerun()

            else:

                st.error(
                    "❌ Invalid Username or Password"
                )

    st.stop()

# =========================================================
# SIDEBAR USER INFO
# =========================================================

st.sidebar.success(
    f"✅ Logged in as {st.session_state.username}"
)

if st.sidebar.button("🚪 Logout"):

    st.session_state.logged_in = False

    st.session_state.username = ""

    st.rerun()

# =========================================================
# DARK / LIGHT MODE
# =========================================================

theme = st.sidebar.toggle(
    "🌙 Dark Mode",
    value=True
)

if theme:

    st.markdown("""
    <style>

    .stApp {
        background-color: #0E1117;
        color: white;
    }

    h1,h2,h3,h4,h5,h6 {
        color: white;
    }

    .stMetric {
        background-color: #1C1F26;
        padding: 15px;
        border-radius: 15px;
    }

    div.stButton > button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        border: none;
        font-size: 18px;
        font-weight: bold;
    }

    section[data-testid="stSidebar"] {
        background-color: #161B22;
    }

    </style>
    """, unsafe_allow_html=True)

else:

    st.markdown("""
    <style>

    .stApp {
        background-color: #F5F7FA;
        color: black;
    }

    h1,h2,h3,h4,h5,h6 {
        color: black;
    }

    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 15px;
        box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
    }

    div.stButton > button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        border: none;
        font-size: 18px;
        font-weight: bold;
    }

    section[data-testid="stSidebar"] {
        background-color: #EAECEF;
    }

    </style>
    """, unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.title("🎓 AI Student Performance Dashboard")
st.markdown(
    "### Machine Learning Based Student Marks Predictor"
)

# =========================================================
# INBUILT DATASET
# =========================================================

@st.cache_data
def load_data():

    data = {

        "StudyHours": [
            2,3,4,5,6,
            7,8,1,9,10,
            4,6,7,5,8,
            3,2,9,10,6
        ],

        "Attendance": [
            60,65,70,75,80,
            85,90,50,95,98,
            72,78,82,76,88,
            66,58,94,99,81
        ],

        "SleepHours": [
            5,6,6,7,7,
            7,8,5,8,8,
            6,7,7,6,8,
            5,5,8,9,7
        ],

        "Marks": [
            45,50,55,60,68,
            72,80,35,88,95,
            58,67,73,62,84,
            49,40,90,97,70
        ]
    }

    return pd.DataFrame(data)

df = load_data()

# =========================================================
# CSV UPLOAD
# =========================================================

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.sidebar.success(
        "Dataset Uploaded Successfully ✅"
    )

# =========================================================
# DATA PREVIEW
# =========================================================

st.subheader("📊 Dataset Preview")

st.dataframe(
    df,
    use_container_width=True
)

# =========================================================
# MODEL SELECTION
# =========================================================

st.sidebar.subheader("🤖 Select ML Model")

model_option = st.sidebar.selectbox(
    "Choose Model",
    [
        "Linear Regression",
        "Random Forest",
        "Decision Tree"
    ]
)

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df[
    [
        "StudyHours",
        "Attendance",
        "SleepHours"
    ]
]

y = df["Marks"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MODEL TRAINING
# =========================================================

if model_option == "Linear Regression":

    model = LinearRegression()

elif model_option == "Random Forest":

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

else:

    model = DecisionTreeRegressor(
        random_state=42
    )

model.fit(X_train, y_train)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# METRICS
# =========================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

r2 = r2_score(
    y_test,
    y_pred
)

# =========================================================
# KPI SECTION
# =========================================================

st.subheader("📈 Dashboard KPIs")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "🎯 Accuracy",
        f"{r2:.2f}"
    )

with col2:

    st.metric(
        "📉 Mean Error",
        f"{mae:.2f}"
    )

with col3:

    st.metric(
        "📚 Students",
        len(df)
    )

with col4:

    st.metric(
        "🤖 Model",
        model_option
    )

# =========================================================
# USER INPUT
# =========================================================

st.subheader("🧠 Student Prediction System")

col1, col2, col3 = st.columns(3)

with col1:

    study_hours = st.slider(
        "📘 Study Hours",
        0,
        12,
        5
    )

with col2:

    attendance = st.slider(
        "🏫 Attendance %",
        0,
        100,
        75
    )

with col3:

    sleep_hours = st.slider(
        "😴 Sleep Hours",
        0,
        12,
        7
    )

# =========================================================
# SUBJECT SELECTION
# =========================================================

subjects = [
    "Maths",
    "Science",
    "English",
    "Computer"
]

selected_subject = st.selectbox(
    "📚 Select Subject",
    subjects
)

subject_multiplier = {
    "Maths": 1.10,
    "Science": 1.05,
    "English": 0.95,
    "Computer": 1.15
}

# =========================================================
# PREDICT BUTTON
# =========================================================

if st.button("🔮 Predict Student Performance"):

    input_data = np.array([
        [
            study_hours,
            attendance,
            sleep_hours
        ]
    ])

    base_prediction = model.predict(input_data)[0]

    prediction = (
        base_prediction *
        subject_multiplier[selected_subject]
    )

    prediction = max(
        0,
        min(prediction, 100)
    )

    st.success(
        f"🎯 Predicted {selected_subject} Marks: {prediction:.2f}"
    )

    # Grade
    if prediction >= 90:
        grade = "A+"

    elif prediction >= 80:
        grade = "A"

    elif prediction >= 70:
        grade = "B"

    elif prediction >= 60:
        grade = "C"

    else:
        grade = "D"

    st.metric(
        "🏅 Predicted Grade",
        grade
    )

    # Performance Meter
    st.subheader("📊 Performance Meter")

    st.progress(
        int(prediction)
    )

    # AI Insights
    st.subheader("🤖 AI Insights")

    if study_hours < 4:

        st.warning(
            "📚 Increase study hours."
        )

    elif study_hours >= 8:

        st.success(
            "🔥 Excellent study habits."
        )

    if attendance < 70:

        st.error(
            "🚨 Attendance is low."
        )

    else:

        st.success(
            "🏆 Attendance is good."
        )

    if sleep_hours < 6:

        st.warning(
            "😴 Sleep is insufficient."
        )

    else:

        st.success(
            "💤 Healthy sleep cycle."
        )

# =========================================================
# ACTUAL VS PREDICTED
# =========================================================

st.subheader("📈 Actual vs Predicted")

chart_df = X_test.copy()

chart_df["Actual Marks"] = y_test.values

chart_df["Predicted Marks"] = y_pred

fig1 = px.scatter(
    chart_df,
    x="Actual Marks",
    y="Predicted Marks",
    color="Predicted Marks",
    title="Actual vs Predicted Marks"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

st.subheader("📊 Feature Importance")

if model_option == "Linear Regression":

    importance_values = model.coef_

else:

    importance_values = model.feature_importances_

importance_df = pd.DataFrame({

    "Feature": X.columns,
    "Importance": importance_values
})

fig2 = px.bar(
    importance_df,
    x="Feature",
    y="Importance",
    color="Importance",
    title="Feature Impact on Marks"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# =========================================================
# MARKS DISTRIBUTION
# =========================================================

st.subheader("📚 Marks Distribution")

fig3 = px.histogram(
    df,
    x="Marks",
    nbins=10,
    title="Student Marks Distribution"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# =========================================================
# LEADERBOARD
# =========================================================

st.subheader("🏆 Student Leaderboard")

def calculate_grade(marks):

    if marks >= 90:
        return "A+"

    elif marks >= 80:
        return "A"

    elif marks >= 70:
        return "B"

    elif marks >= 60:
        return "C"

    else:
        return "D"

df["Grade"] = df["Marks"].apply(
    calculate_grade
)

df["Rank"] = df["Marks"].rank(
    ascending=False,
    method="dense"
).astype(int)

leaderboard_df = df.sort_values(
    by="Marks",
    ascending=False
)

st.dataframe(
    leaderboard_df[
        [
            "Rank",
            "StudyHours",
            "Attendance",
            "SleepHours",
            "Marks",
            "Grade"
        ]
    ],
    use_container_width=True
)

# =========================================================
# DOWNLOAD RESULTS
# =========================================================

st.subheader("⬇ Download Results")

csv = leaderboard_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download CSV",
    data=csv,
    file_name="student_dashboard_results.csv",
    mime="text/csv"
)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "🚀 Built with Streamlit, Machine Learning & AI"
)