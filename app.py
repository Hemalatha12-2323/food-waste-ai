# Flask[Backend]

from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
weather = pickle.load(open("weather.pkl", "rb"))
event = pickle.load(open("event.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    w = request.form["weather"]
    e = request.form["event"]

    w_enc = weather.transform([w])[0]
    e_enc = event.transform([e])[0]

    prediction = model.predict([[w_enc, e_enc]])
    result = round(prediction[0], 2)

    # ✅ ADDED LOGIC (Food Waste + Suggestion)
    stock = 200  # assumed current stock
    waste = stock - result

    if waste > 20:
        suggestion = "Reduce stock tomorrow ⚠️"
    elif result > stock:
        suggestion = "Increase stock 📈"
    else:
        suggestion = "Stock is optimal ✅"

    return render_template("index.html",
                           prediction=result,
                           waste=round(waste, 2),
                           suggestion=suggestion)

if __name__ == "__main__":
    app.run(debug=True)
