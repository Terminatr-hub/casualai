import os
import pandas as pd
from flask import Flask, render_template, send_from_directory, jsonify, request
from werkzeug.utils import secure_filename
from core.analyzer import CausalAnalyzer

app = Flask(__name__)
# Add upload config
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400
    if file and file.filename.endswith('.csv'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read headers to return to user
        try:
            df = pd.read_csv(filepath, nrows=0)
            columns = df.columns.tolist()
            return jsonify({
                "status": "success", 
                "filepath": filepath,
                "columns": columns
            })
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 400
            
    return jsonify({"status": "error", "message": "Invalid file type. Must be CSV."}), 400

@app.route('/api/analyze', methods=['POST'])
def run_analysis():
    data = request.json
    csv_path = data.get('csv_path')
    treatment = data.get('treatment')
    outcome = data.get('outcome')
    
    if not all([csv_path, treatment, outcome]):
        return jsonify({"status": "error", "message": "Missing required parameters."}), 400
        
    try:
        analyzer = CausalAnalyzer(OUTPUT_DIR)
        result = analyzer.analyze(csv_path, treatment, outcome)
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/results')
def get_results():
    results_path = os.path.join(OUTPUT_DIR, "results.txt")
    if os.path.exists(results_path):
        with open(results_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return jsonify({"status": "success", "content": content})
    return jsonify({"status": "error", "message": "Results not found. Run analysis first."})

@app.route('/outputs/<path:filename>')
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
