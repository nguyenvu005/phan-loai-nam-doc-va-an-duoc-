from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model, scaler, features list
model = joblib.load("xgb_model.joblib")
scaler = joblib.load("scaler.joblib")
all_features = joblib.load("features.joblib")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # Tạo dict tất cả feature = 0
        input_data = {feature: 0 for feature in all_features}

        # Mapping dữ liệu từ form
        for key in request.form:
            value = request.form[key]
            col_name = f"{key}_{value}"   # ví dụ: odor_foul
            if col_name in input_data:
                input_data[col_name] = 1

        # Chuyển thành DataFrame
        X_input = pd.DataFrame([input_data])

        # Chuẩn hóa
        X_scaled = scaler.transform(X_input)

        # Dự đoán
        pred = model.predict(X_scaled)[0]
        prediction = "🍄 Nấm ĂN ĐƯỢC" if pred == 0 else "☠️ Nấm ĐỘC"

    return render_template("index.html", prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
