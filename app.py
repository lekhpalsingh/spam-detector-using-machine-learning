from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("feature.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    result = ""

    if request.method == "POST":

        message = request.form["message"]

        # Convert text into TF-IDF features
        message_vector = vectorizer.transform([message])

        prediction = model.predict(message_vector)[0]

        if prediction == 0:
            result = "Spam Mail ❌"
        else:
            result = "Not Spam (Ham) ✅"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)