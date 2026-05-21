from flask import Flask, render_template, request
from model import model

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    study_hours = float(request.form["study_hours"])
    attendance = float(request.form["attendance"])
    sleep_hours = float(request.form["sleep_hours"])
    previous_score = float(request.form["previous_score"])
    exam_score = float(request.form["exam_score"])

    data = [[
    study_hours,
    attendance,
    sleep_hours,
    previous_score,
    exam_score
]]

   

    prediction = model.predict(data)

    return render_template(
        "index.html",
        result=prediction[0]
    )


if __name__ == "__main__":
    app.run(debug=True)