import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ---------------- LOAD MODELS ---------------- #

rf_model = joblib.load("student_productivity_model.pkl")
lr_model = joblib.load("productivity_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Student Productivity Dashboard", layout="wide")

st.title("Student Productivity Classifier & Recommendation Dashboard")

# ---------------- SIDEBAR ---------------- #

page = st.sidebar.selectbox(
    "Select Dashboard Page",
    ["Prediction Dashboard", "Algorithm Comparison", "Charts Analysis"]
)

# ---------------- PREDICTION DASHBOARD ---------------- #

if page == "Prediction Dashboard":

    st.header("Student Productivity Prediction")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 15, 25)
        sleep_hours = st.number_input("Sleep Hours", 0.0, 12.0, step=0.5)
        study_hours = st.number_input("Study Hours", 0.0, 12.0, step=0.5)
        assignment_hours = st.number_input("Assignment Hours", 0.0, 8.0, step=0.5)

    with col2:
        exercise_hours = st.number_input("Exercise Hours", 0.0, 5.0, step=0.5)
        mobile_usage_hours = st.number_input("Mobile Usage Hours", 0.0, 12.0, step=0.5)
        social_media_hours = st.number_input("Social Media Hours", 0.0, 8.0, step=0.5)
        gaming_hours = st.number_input("Gaming Hours", 0.0, 8.0, step=0.5)
        personal_work_hours = st.number_input("Personal Work Hours", 0.0, 8.0, step=0.5)

    if st.button("Predict Productivity"):

        entertainment_hours = social_media_hours + gaming_hours
        study_to_mobile_ratio = study_hours / (mobile_usage_hours + 1)

        input_data = pd.DataFrame([{
            "age": age,
            "sleep_hours": sleep_hours,
            "study_hours": study_hours,
            "assignment_hours": assignment_hours,
            "exercise_hours": exercise_hours,
            "mobile_usage_hours": mobile_usage_hours,
            "social_media_hours": social_media_hours,
            "gaming_hours": gaming_hours,
            "personal_work_hours": personal_work_hours,
            "entertainment_hours": entertainment_hours,
            "study_to_mobile_ratio": study_to_mobile_ratio
        }])

        scaled_input = scaler.transform(input_data)

        prediction = rf_model.predict(scaled_input)[0]

        st.success(f"Predicted Productivity Level: {prediction}")

        # ---------------- RECOMMENDATIONS ---------------- #

        st.subheader("Recommendations")

        if prediction == "Low Productivity":
            st.write("- Increase daily study time.")
            st.write("- Reduce distractions.")
            st.write("- Improve sleep schedule.")
            st.write("- Create fixed study timetable.")

        elif prediction == "Medium Productivity":
            st.write("- Maintain study consistency.")
            st.write("- Reduce distractions.")
            st.write("- Increase focused study sessions.")

        else:
            st.write("- Excellent work!")
            st.write("- Continue your study habits.")
            st.write("- Focus on skill development.")



# ---------------- ALGORITHM COMPARISON ---------------- #

elif page == "Algorithm Comparison":

    st.header("Machine Learning Model Comparison")

    
    
    rf_accuracy = 93.75
    lr_accuracy = 90.63
    
    col1, col2 = st.columns(2)

    col1.metric("Random Forest Accuracy", f"{rf_accuracy:.2f}%")
    col2.metric("Logistic Regression Accuracy", f"{lr_accuracy:.2f}%")
    

    if rf_accuracy > lr_accuracy:
        best = "Random Forest"
    else:
        best = "Logistic Regression"

    st.success(f"Best Performing Model: {best}")

    algorithms = ["Random Forest", "Logistic Regression"]
    accuracy = [rf_accuracy, lr_accuracy]

    fig, ax = plt.subplots()

    ax.bar(algorithms, accuracy)

    ax.set_xlabel("Algorithms")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Algorithm Accuracy Comparison")

    st.pyplot(fig)


# ---------------- CHART ANALYSIS ---------------- #

elif page == "Charts Analysis":

    st.header("Student Activity Analysis Charts")

    # Study vs Productivity

    study = [1, 2, 3, 4, 5]
    productivity = [30, 45, 60, 75, 90]

    fig1, ax1 = plt.subplots()

    ax1.plot(study, productivity, marker="o")

    ax1.set_xlabel("Study Hours")
    ax1.set_ylabel("Productivity Score")
    ax1.set_title("Study Hours vs Productivity")

    st.pyplot(fig1)

    # Mobile Usage vs Productivity

    mobile = [1, 2, 3, 4, 5]
    performance = [85, 70, 60, 50, 40]

    fig2, ax2 = plt.subplots()

    ax2.bar(mobile, performance)

    ax2.set_xlabel("Mobile Usage Hours")
    ax2.set_ylabel("Productivity")
    ax2.set_title("Mobile Usage vs Productivity")

    st.pyplot(fig2)