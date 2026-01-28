import os
from datetime import datetime
from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.models import model_from_json
from tensorflow.keras import backend as K
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import hashlib
import cv2

# ---------------- PATCH FOR TENSORFLOW MD5 ----------------
_real_md5 = hashlib.md5
def _patched_md5(data=b"", *args, **kwargs):
    return _real_md5(data)
hashlib.md5 = _patched_md5

# ---------------- PATHS ----------------
UPLOAD_FOLDER = "static/data"
REPORT_FOLDER = "static/reports"
MODEL_JSON = "model/model.json"
MODEL_WEIGHTS = "model/model.h5"
ALLOWED_EXT = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["REPORT_FOLDER"] = REPORT_FOLDER

# ---------------- SKIN DATA ----------------
SKIN_DATA = {
    0: {
        "name": "Actinic Keratoses (Solar Keratoses) / Bowen’s disease",
        "symptoms": [
            "Rough, scaly, dry patches on sun-exposed skin.",
            "Pink/red lesions with sandpaper-like texture.",
            "Lesions may itch or burn.",
            "Crusting or thickening develops slowly.",
            "Precancerous condition requiring monitoring."
        ],
        "solution": [
            "Daily sunscreen SPF 30+.",
            "Sun avoidance during peak hours.",
            "Cryotherapy or topical creams.",
            "Regular dermatologist check-ups."
        ],
        "reason": [
            "Long-term UV exposure damaging skin cell DNA.",
            "Fair skin increases susceptibility.",
            "Aging reduces DNA repair ability.",
            "Weakened immune system increases risk.",
            "Chronic sunburn accelerates cell mutation."
        ],
        "specialist": "Dermatologist"
    },

    1: {
        "name": "Basal Cell Carcinoma",
        "symptoms": [
            "Shiny pearly bump with visible blood vessels.",
            "Open sore that bleeds or doesn’t heal.",
            "Flat patch with raised edge.",
            "Common on face, nose, ears.",
            "Can ulcerate if untreated."
        ],
        "solution": [
            "Surgical excision or Mohs surgery.",
            "Topical therapy for superficial cases.",
            "Strict sun protection.",
            "Regular oncology screening."
        ],
        "reason": [
            "DNA mutation caused by long-term UV exposure.",
            "Genetic predisposition increases risk.",
            "Higher risk in fair-skinned individuals.",
            "Weakened immune system.",
            "Radiation or chemical exposure."
        ],
        "specialist": "Dermato-Oncologist"
    },

    2: {
        "name": "Benign Keratosis",
        "symptoms": [
            "Brown/tan/black wart-like growth.",
            "Greasy or waxy texture.",
            "'Stuck-on' raised appearance.",
            "Itches occasionally.",
            "Completely benign."
        ],
        "solution": [
            "Usually no treatment needed.",
            "Cryotherapy or shave removal.",
            "Avoid scratching to prevent irritation.",
            "Consult if sudden rapid change occurs."
        ],
        "reason": [
            "Age-related buildup of keratinocytes.",
            "Genetic tendency.",
            "Friction may increase occurrence.",
            "Not caused by sunlight.",
            "Harmless skin overgrowth."
        ],
        "specialist": "Dermatologist"
    },

    3: {
        "name": "Dermatofibroma",
        "symptoms": [
            "Small, firm skin nodule.",
            "Brown/pink coloration.",
            "Dimple sign when pinched.",
            "Non-cancerous and stable.",
            "Usually painless."
        ],
        "solution": [
            "No treatment unless cosmetic.",
            "Surgical removal if needed.",
            "Laser to reduce pigmentation.",
            "Monitor for unexpected changes."
        ],
        "reason": [
            "Often caused by minor skin injury.",
            "Fibroblast overgrowth.",
            "More common in adults.",
            "Immunological reaction to trauma.",
            "Benign scar-like tissue."
        ],
        "specialist": "Dermatologist"
    },

    4: {
        "name": "Melanoma",
        "symptoms": [
            "Dark irregular mole.",
            "Rapid color/size/shape changes.",
            "ABCDE asymmetry signs.",
            "Can bleed or crust.",
            "Spreads aggressively if untreated."
        ],
        "solution": [
            "Urgent dermatology + oncology referral.",
            "Surgical removal with clear margins.",
            "Lymph node biopsy if needed.",
            "Immunotherapy for late stage.",
            "Full-body skin monitoring."
        ],
        "reason": [
            "UV radiation damages melanocyte DNA.",
            "Severe or repeated sunburns.",
            "Genetic predisposition.",
            "Fair skin and light eyes increase risk.",
            "Compromised immune system.",
            "Abnormal melanocyte growth."
        ],
        "specialist": "Oncologist / Dermato-Oncologist"
    },

    5: {
        "name": "Melanocytic Nevi (Common Moles)",
        "symptoms": [
            "Round or oval brown spot.",
            "Uniform shape and color.",
            "Can be flat or slightly raised.",
            "Stable over years.",
            "Benign unless showing changes."
        ],
        "solution": [
            "Regular monitoring.",
            "Derm consult if irregular.",
            "Optional cosmetic removal.",
            "Use sunscreen daily."
        ],
        "reason": [
            "Clustered melanocytes.",
            "Genetic factors.",
            "Darkens with sun exposure.",
            "Hormonal changes.",
            "Harmless unless rapid change occurs."
        ],
        "specialist": "Dermatologist"
    },

    6: {
        "name": "Vascular Skin Lesion",
        "symptoms": [
            "Red, purple, or blue marks.",
            "May blanch when pressed.",
            "Raised or flat appearance.",
            "May bleed if scratched.",
            "Benign but grows with age."
        ],
        "solution": [
            "Usually harmless.",
            "Laser or electrocautery if needed.",
            "Avoid scratching.",
            "Monitor for rapid growth."
        ],
        "reason": [
            "Overgrowth of blood vessels.",
            "Age-related vascular changes.",
            "Genetic predisposition.",
            "Hormonal influences.",
            "Minor trauma can trigger."
        ],
        "specialist": "Vascular Dermatologist"
    }
}

# ---------------- HELPER ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

# ---------------- ADVANCED HAIR REMOVAL ----------------
def remove_hair_noise(input_path, output_path, threshold_value):
    img = cv2.imread(input_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Slight smoothing to enhance hair contrast
    blur = cv2.medianBlur(gray, 5)

    # Bigger kernel to detect thick hair
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel)

    # User-controlled threshold
    _, thresh = cv2.threshold(blackhat, threshold_value, 255, cv2.THRESH_BINARY)

    # Expand mask to remove all hair completely
    mask = cv2.dilate(thresh, np.ones((3, 3), np.uint8), iterations=2)

    # Inpaint (best method for skin)
    clean = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)

    cv2.imwrite(output_path, clean)
    return output_path

# ---------------- PDF GENERATION ----------------
def generate_pdf(patient_name, report_filename, image_path, disease_info, pred_probs):
    file_path = os.path.join(app.config["REPORT_FOLDER"], report_filename)
    c = canvas.Canvas(file_path, pagesize=A4)
    width, height = A4
    margin = 50
    y = height - margin

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "Skin Lesion Diagnosis Report")
    y -= 30

    # Patient & Date
    c.setFont("Helvetica", 11)
    c.drawString(margin, y, f"Patient Name: {patient_name}")
    c.drawString(350, y, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 25

    # Predicted Disease
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Predicted Disease:")
    c.setFont("Helvetica", 11)
    c.drawString(margin+150, y, disease_info["name"])
    y -= 25

    # Probabilities
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Class Probabilities:")
    y -= 18
    for cls, prob in pred_probs:
        c.setFont("Helvetica", 10)
        c.drawString(margin+15, y, f"- {cls}: {prob:.2f}%")
        y -= 14

    # Symptoms
    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Symptoms:")
    y -= 18
    for s in disease_info["symptoms"]:
        c.setFont("Helvetica", 10)
        c.drawString(margin+15, y, f"- {s}")
        y -= 14

    # Reason
    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Reasons / Causes:")
    y -= 18
    for r in disease_info["reason"]:
        c.setFont("Helvetica", 10)
        c.drawString(margin+15, y, f"- {r}")
        y -= 14

    # Specialist
    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Recommended Specialist:")
    y -= 18
    c.setFont("Helvetica", 11)
    c.drawString(margin+15, y, disease_info["specialist"])

    # Solutions
    y -= 26
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Treatment Suggestions:")
    y -= 18
    for s in disease_info["solution"]:
        c.setFont("Helvetica", 10)
        c.drawString(margin+15, y, f"- {s}")
        y -= 14

    # Add image page
    if os.path.exists(image_path):
        c.showPage()
        c.drawImage(image_path, 150, 200, width=300, height=300)

    c.save()
    return file_path


# ---------------- MODEL LOAD ----------------
def load_model_from_files():
    with open(MODEL_JSON) as f:
        model = model_from_json(f.read())
    model.load_weights(MODEL_WEIGHTS)
    return model

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploaded", methods=["POST"])
def uploaded():
    file = request.files.get("file")
    patient_name = request.form.get("name", "Unknown")

    if not file or not allowed_file(file.filename):
        return "Invalid file", 400

    # Save file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = secure_filename(f"{timestamp}_{file.filename}")
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    # Predict
    model = load_model_from_files()
    img = load_img(file_path, target_size=(224, 224))
    img = np.expand_dims(img_to_array(img) / 255.0, 0)

    preds = model.predict(img)[0]
    pred_idx = np.argmax(preds)
    pred_percent = preds[pred_idx] * 100

    pred_probs = [(SKIN_DATA[i]["name"], preds[i] * 100) for i in range(len(preds))]
    disease_info = SKIN_DATA[pred_idx]

    # Generate PDF
    report_name = f"report_{patient_name}_{timestamp}.pdf"
    generate_pdf(patient_name, report_name, file_path, disease_info, pred_probs)

    K.clear_session()

    # Return data to template
    return render_template(
        "uploaded.html",
        img_file=filename,
        disease=disease_info["name"],
        accuracy=round(pred_percent, 2),
        symptoms=disease_info["symptoms"],
        solution=disease_info["solution"],
        reason=disease_info["reason"],
        specialist=disease_info["specialist"],
        prob_list=[{"name": n, "prob": round(p, 2)} for n, p in pred_probs],
        report_file=report_name,
        patient_name=patient_name
    )


@app.route("/denoise", methods=["POST"])
def denoise():
    img_file = request.form.get("img_file")
    threshold_value = int(request.form.get("threshold", 30))
    patient_name = request.form.get("patient_name")

    original_path = os.path.join(app.config["UPLOAD_FOLDER"], img_file)

    cleaned_name = "cleaned_" + img_file
    cleaned_path = os.path.join(app.config["UPLOAD_FOLDER"], cleaned_name)

    remove_hair_noise(original_path, cleaned_path, threshold_value)

    return render_template(
        "denoised.html",
        original=img_file,
        cleaned=cleaned_name,
        patient_name=patient_name,
        threshold=threshold_value
    )


@app.route("/reports/<filename>")
def reports(filename):
    return send_from_directory(app.config["REPORT_FOLDER"], filename, as_attachment=True)


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
