from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained ML model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        prediction_text=None,
        improvement_tips=None,
        study_hours="",
        attendance="",
        previous_marks=""
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        previous_marks = float(request.form["previous_marks"])

        # Prediction
        prediction = model.predict([[study_hours, attendance, previous_marks]])

        if prediction[0] == 1:
            result = "Pass ✅"
            suggestions = [
                "Maintain consistency in daily studies",
                "Keep attendance above 75%",
                "Revise regularly and solve mock tests",
                "Set higher academic goals 🚀"
            ]
        else:
            result = "Fail ❌"
            suggestions = []

            if study_hours < 3:
                suggestions.append("Increase daily study time to at least 4–5 hours")

            if attendance < 75:
                suggestions.append("Improve attendance to minimum 75%")

            if previous_marks < 50:
                suggestions.append("Focus on weak subjects and fundamentals")

            suggestions.extend([
                "Practice previous year question papers",
                "Seek guidance from teachers or mentors"
            ])

        return render_template(
            "index.html",
            prediction_text=result,
            improvement_tips=suggestions,
            study_hours=study_hours,
            attendance=attendance,
            previous_marks=previous_marks
        )

    except ValueError:
        return render_template(
            "index.html",
            prediction_text="Invalid Input ❌",
            improvement_tips=["Please enter valid numeric values only"],
            study_hours="",
            attendance="",
            previous_marks=""
        )


if __name__ == "__main__":
    app.run(debug=True)
