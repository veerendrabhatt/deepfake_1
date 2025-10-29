import io
import base64
from flask import Flask, render_template, request, jsonify
from PIL import Image
from explainable_ai import DeepfakeExplainer
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# Initialize explainable AI system (includes prediction capability)
print("Loading model and initializing explainable AI system...")
try:
    explainer = DeepfakeExplainer()
    print("✓ Explainable AI system ready!")
except Exception as e:
    print(f"❌ Error initializing explainer: {e}")
    explainer = None

def predict_image(image):
    """Takes a PIL image and returns prediction and confidence using explainer"""
    if explainer is None:
        return "Error", 0.0
    try:
        # Prefer the model-backed prediction from explain_prediction so label/confidence are accurate
        result = explainer.explain_prediction(image)
        if isinstance(result, dict):
            label = result.get("prediction_label", "unknown")
            confidence = result.get("confidence", 0.0)
            return label, confidence
        # If explain_prediction returned a tuple-like, try to unpack
        if isinstance(result, (list, tuple)) and len(result) >= 2:
            return result[0], result[1]
        # otherwise fallback to simple_predict
        return explainer.simple_predict(image)
    except Exception as e:
        print(f"Prediction error (explain_prediction): {e}")
        try:
            return explainer.simple_predict(image)
        except Exception as e2:
            print(f"Fallback simple_predict failed: {e2}")
            return "Error", 0.0

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"})

    try:
        # Read image
        image = Image.open(file.stream).convert("RGB")

        # Basic prediction
        label, confidence = predict_image(image)

        # Generate explainable AI analysis
        explanation_result = explainer.explain_prediction(image)

        # Encode original image as base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

        response_data = {
            "success": True,
            "prediction": label,
            "confidence": confidence,
            "image_data": img_str,
            "filename": file.filename
        }

        # Add explainable AI data if successful
        if explanation_result["success"]:
            response_data.update({
                "explainable_ai": {
                    "heatmap_overlay": explanation_result["heatmap_overlay"],
                    "detailed_analysis": explanation_result["detailed_analysis"],
                    "region_analysis": explanation_result["region_analysis"],
                    "explanation": explanation_result["explanation"]
                }
            })
        else:
            response_data["explainable_ai_error"] = explanation_result.get("error", "Unknown error")

        return jsonify(response_data)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/explain", methods=["POST"])
def explain_only():
    """Endpoint specifically for generating explanations"""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"})

    try:
        # Read image
        image = Image.open(file.stream).convert("RGB")
        
        # Generate comprehensive explanation
        explanation_result = explainer.explain_prediction(image)
        
        if explanation_result["success"]:
            return jsonify({
                "success": True,
                "explanation": explanation_result
            })
        else:
            return jsonify({
                "success": False,
                "error": explanation_result.get("error", "Failed to generate explanation")
            })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
