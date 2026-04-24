from flask import Flask, render_template, request, jsonify
from model import init_model

app = Flask(__name__)

# Initialize our clean and simplified model once
crop_model = init_model()

@app.route('/')
def index():
    # 1. Load Summary and Dropdown Options
    summary, options = crop_model.get_summary_and_options()
    
    # 2. Render Template with Data
    return render_template(
        'index.html', 
        metrics=crop_model.metrics_results, 
        options=options, 
        summary=summary, 
        stats=crop_model.stats_results
    )

@app.route('/analytics')
def analytics():
    # Provide all pre-calculated visualization data points
    viz_data = crop_model.get_visualization_data()
    return jsonify(viz_data)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        user_input_data = request.json
        predicted_yield = crop_model.predict(user_input_data)
        return jsonify({"success": True, "prediction": predicted_yield})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
