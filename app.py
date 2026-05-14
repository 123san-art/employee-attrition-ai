import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Employee Attrition Prediction System",
    page_icon="🚀",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Poppins:wght@300;400;500;600&display=swap" rel="stylesheet">

<style>

/* ---------------- GLOBAL ---------------- */

html, body, [class*="css"] {

    font-family: 'Poppins', sans-serif;
    color: white;
}

/* ---------------- MAIN APP ---------------- */

.stApp {

    background:
    radial-gradient(circle at top left, rgba(162,89,255,0.25), transparent 25%),
    radial-gradient(circle at bottom right, rgba(140,82,255,0.20), transparent 30%),
    linear-gradient(135deg, #090014 0%, #140022 40%, #1c0033 100%);

    min-height: 100vh;

    color: white;

    overflow-x: hidden;

    position: relative;
}

/* ---------------- SPACE OBJECTS ---------------- */

.stApp::before {

    content: "";

    position: fixed;

    top: 0;
    left: 0;

    width: 100%;
    height: 100%;

    pointer-events: none;

    z-index: -1;

    background-image:

    url("https://cdn-icons-png.flaticon.com/512/4712/4712109.png"),
    url("https://cdn-icons-png.flaticon.com/512/3212/3212608.png"),
    url("https://cdn-icons-png.flaticon.com/512/4140/4140047.png"),
    radial-gradient(circle, rgba(255,255,255,0.7) 1px, transparent 2px);

    background-size:
    120px,
    140px,
    110px,
    140px 140px;

    background-position:
    2% 70%,
    50% 5%,
    92% 65%,
    center;

    background-repeat:
    no-repeat,
    no-repeat,
    no-repeat,
    repeat;

    opacity: 0.14;

    animation: floatObjects 10s ease-in-out infinite;
}

/* ---------------- FLOAT ANIMATION ---------------- */

@keyframes floatObjects {

    0% {
        transform: translateY(0px);
    }

    50% {
        transform: translateY(-10px);
    }

    100% {
        transform: translateY(0px);
    }
}

/* ---------------- TITLE ---------------- */


.main-title {

    text-align: center;

    font-size: 60px;

    font-family: 'Orbitron', sans-serif;

    font-weight: 800;

    background: linear-gradient(
    90deg,
    #c084fc,
    #a855f7,
    #9333ea
    );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;

    text-shadow:
    0 0 10px rgba(168,85,247,0.8),
    0 0 30px rgba(147,51,234,0.8);

    animation: fadein 1.5s ease;
}


/* ---------------- SUBTITLE ---------------- */

.subtitle {

    text-align: center;

    color: #f3e8ff;

    font-size: 20px;

    margin-bottom: 40px;
}

/* ---------------- GLASS CARD ---------------- */

.glass-card {

    background: rgba(255,255,255,0.05);

    border-radius: 25px;

    padding: 35px;

    backdrop-filter: blur(18px);

    border: 1px solid rgba(168,85,247,0.25);

    box-shadow:
    0 0 20px rgba(168,85,247,0.20),
    0 0 40px rgba(147,51,234,0.10);
}

/* ---------------- LABELS ---------------- */

label {

    color: white !important;

    font-weight: 500 !important;
}

/* ---------------- INPUTS ---------------- */

.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {

    background: rgba(20,10,40,0.85) !important;

    color: white !important;

    border-radius: 14px !important;

    border: 1px solid rgba(168,85,247,0.5) !important;
}

/* ---------------- SLIDER ---------------- */

.stSlider > div > div {

    color: #c084fc !important;
}

/* ---------------- BUTTON ---------------- */

.stButton > button {

    width: 100%;

    height: 65px;

    border-radius: 18px;

    border: none;

    background: linear-gradient(
    90deg,
    #9333ea,
    #a855f7,
    #d8b4fe
    );

    color: white;

    font-size: 24px;

    font-weight: 700;

    font-family: 'Orbitron', sans-serif;

    box-shadow:
    0 0 15px rgba(168,85,247,0.7),
    0 0 35px rgba(147,51,234,0.5);

    transition: 0.3s ease;
}

.stButton > button:hover {

    transform: scale(1.02);

    box-shadow:
    0 0 25px rgba(192,132,252,0.9),
    0 0 50px rgba(147,51,234,0.8);
}

/* ---------------- SIDEBAR ---------------- */

section[data-testid="stSidebar"] {

    background: rgba(10,0,25,0.95);

    border-right: 1px solid rgba(168,85,247,0.2);
}

.sidebar-title {

    font-family: 'Orbitron', sans-serif;

    color: #d8b4fe;
}

/* ---------------- RESULT CARD ---------------- */

.result-card {

    padding: 30px;

    border-radius: 25px;

    text-align: center;

    margin-top: 25px;

    backdrop-filter: blur(18px);
}

/* ---------------- FOOTER ---------------- */

.footer {

    text-align: center;

    color: #f3e8ff;

    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        "<h2 class='sidebar-title'>🤖 AI Dashboard</h2>",
        unsafe_allow_html=True
    )

    st.write("### 🚀 About Project")
    st.write("Employee attrition prediction using Machine Learning.")

    st.write("### 🧠 ML Model")
    st.write("Logistic Regression")

    st.write("### 📊 Performance")
    st.write("Accuracy : 63%")
    st.write("F1 Score : 0.40")
    st.write("ROC AUC : 0.77")

# ---------------- HEADER ----------------

st.markdown(
    "<div class='main-title'>EMPLOYEE ATTRITION PREDICTION SYSTEM</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>AI Powered HR Prediction Dashboard</div>",
    unsafe_allow_html=True
)

# ---------------- MAIN CARD ----------------

st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

# ---------------- LEFT ----------------

with col1:

    Age = st.number_input("👤 Age", 18, 65, 30)

    MonthlyIncome = st.number_input(
        "💰 Monthly Income",
        1000,
        100000,
        10000
    )

    DistanceFromHome = st.number_input(
        "🏠 Distance From Home",
        1,
        100,
        5
    )

    JobSatisfaction = st.slider(
        "💼 Job Satisfaction",
        1,
        4,
        2
    )

    EnvironmentSatisfaction = st.slider(
        "🌍 Environment Satisfaction",
        1,
        4,
        2
    )

# ---------------- RIGHT ----------------

with col2:

    BusinessTravel = st.selectbox(
        "🧳 Business Travel",
        ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    )

    OverTime = st.selectbox(
        "⏰ Overtime",
        ["Yes", "No"]
    )

    Gender = st.selectbox(
        "🧑 Gender",
        ["Male", "Female"]
    )

    YearsAtCompany = st.number_input(
        "🏢 Years At Company",
        0,
        40,
        5
    )

    WorkLifeBalance = st.slider(
        "⚖️ Work Life Balance",
        1,
        4,
        2
    )

st.write("")

predict = st.button("⚡ Predict Attrition")

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ENCODING ----------------

OverTime = 1 if OverTime == "Yes" else 0
Gender = 1 if Gender == "Male" else 0

travel_map = {
    "Non-Travel": 0,
    "Travel_Rarely": 1,
    "Travel_Frequently": 2
}

BusinessTravel = travel_map[BusinessTravel]

# ---------------- INPUT DATA ----------------

input_data = pd.DataFrame(columns=feature_names)
input_data.loc[0] = 0

data = {

    'Age': Age,
    'MonthlyIncome': MonthlyIncome,
    'DistanceFromHome': DistanceFromHome,
    'JobSatisfaction': JobSatisfaction,
    'EnvironmentSatisfaction': EnvironmentSatisfaction,
    'BusinessTravel': BusinessTravel,
    'OverTime': OverTime,
    'Gender': Gender,
    'YearsAtCompany': YearsAtCompany,
    'WorkLifeBalance': WorkLifeBalance
}

for col, value in data.items():

    if col in input_data.columns:

        input_data[col] = value

scaled_data = scaler.transform(input_data)

# ---------------- PREDICTION ----------------

if predict:

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    # ---------------- GAUGE ----------------

    fig = go.Figure(go.Indicator(

        mode="gauge+number",

        value=probability * 100,

        number={'suffix': "%"},

        gauge={

            'axis': {'range': [0, 100]},

            'bar': {'color': "#c084fc"},

            'bgcolor': "#140022",

            'borderwidth': 2,

            'bordercolor': "#c084fc",

            'steps': [
                {'range': [0, 40], 'color': "#3b0764"},
                {'range': [40, 70], 'color': "#6b21a8"},
                {'range': [70, 100], 'color': "#9333ea"}
            ]
        }
    ))

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",

        font={'color': "white"},

        height=350
    )

    # ---------------- RESULT ----------------

    if prediction == 1:

        st.markdown(f"""

        <div class='result-card'
        style="
        background: rgba(255,0,120,0.08);
        border:1px solid rgba(255,0,120,0.3);
        box-shadow:0 0 30px rgba(255,0,120,0.3);
        ">

        <h2 style='color:#ff4dd2;'>
        ⚠ HIGH ATTRITION RISK
        </h2>

        <h3>
        Employee may leave the company
        </h3>

        <h2>
        Probability : {probability*100:.2f}%
        </h2>

        </div>

        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""

        <div class='result-card'
        style="
        background: rgba(168,85,247,0.08);
        border:1px solid rgba(168,85,247,0.3);
        box-shadow:0 0 30px rgba(168,85,247,0.3);
        ">

        <h2 style='color:#d8b4fe;'>
        ✅ LOW ATTRITION RISK
        </h2>

        <h3>
        Employee likely to stay
        </h3>

        <h2>
        Probability : {probability*100:.2f}%
        </h2>

        </div>

        """, unsafe_allow_html=True)

    st.plotly_chart(fig, use_container_width=True)

# ---------------- FOOTER ----------------

st.markdown(
    "<div class='footer'>🚀 Developed using Streamlit • Machine Learning • Scikit-Learn</div>",
    unsafe_allow_html=True
)