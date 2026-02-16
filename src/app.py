import os
import shutil
from datetime import datetime
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from flask import Flask, render_template, request, redirect, url_for, abort, send_file
from werkzeug.utils import secure_filename
from pymongo import MongoClient
from bson import ObjectId
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pdfkit

# -----------------------------------------------------------
# 🧩 Windows wkhtmltopdf Configuration
# -----------------------------------------------------------
path_wkhtmltopdf = r"C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe"
config = pdfkit.configuration(wkhtmltopdf=path_wkhtmltopdf)

# -----------------------------------------------------------
# 📁 Flask Setup & Directories
# -----------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['RESULT_FOLDER'] = os.path.join(BASE_DIR, 'results', 'explain')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, 'results'), exist_ok=True)

# -----------------------------------------------------------
# 🧠 MongoDB Connection
# -----------------------------------------------------------
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/lung_xai")
client = MongoClient(MONGO_URI)
db = client["lung_xai"]
results_col = db["results"]
patients_col = db["patients"]

# -----------------------------------------------------------
# 🩻 Model Setup (ResNet-18)
# -----------------------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'lung_cancer_resnet18.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# -----------------------------------------------------------
# 🧮 Helper ID Generators
# -----------------------------------------------------------
def next_patient_code():
    latest = patients_col.find_one(sort=[("patient_number", -1)])
    n = (latest["patient_number"] + 1) if latest and "patient_number" in latest else 1
    return n, f"P-{datetime.now().year}-{n:03d}"

def next_case_code():
    latest = results_col.find_one(sort=[("case_number", -1)])
    n = (latest["case_number"] + 1) if latest and "case_number" in latest else 1
    return n, f"CASE-{datetime.now().year}-{n:03d}"

# -----------------------------------------------------------
# 🎯 Grad-CAM Function with Lung Region Detection
# -----------------------------------------------------------
def generate_gradcam_with_region(image_path, save_path_png):
    npz = np.load(image_path)
    img = npz['arr_0'] if 'arr_0' in npz else npz
    img = cv2.resize(img, (224, 224))
    img3 = np.stack([img] * 3, axis=-1)
    tensor = transform(img3).unsqueeze(0).to(device).float()

    grads, acts = [], []
    def fwd_hook(m, i, o): acts.append(o)
    def bwd_hook(m, gi, go): grads.append(go[0])
    target = model.layer4[-1]
    h1 = target.register_forward_hook(fwd_hook)
    h2 = target.register_full_backward_hook(bwd_hook)

    out = model(tensor)
    pred_idx = out.argmax(dim=1).item()
    score = out[:, pred_idx]
    model.zero_grad()
    score.backward()

    grad = grads[0].detach().cpu().numpy()[0]
    act = acts[0].detach().cpu().numpy()[0]
    weights = grad.mean(axis=(1, 2))
    cam = np.maximum(np.sum(weights[:, None, None] * act, axis=0), 0)
    cam = cv2.resize(cam, (224, 224))
    cam = cam / (cam.max() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, 0.5, np.uint8(255 * img3), 0.5, 0)
    cv2.imwrite(save_path_png, overlay)

    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    vertical = "Upper" if y < 75 else "Middle" if y < 150 else "Lower"
    horizontal = "Left" if x < 112 else "Right"
    region = f"{vertical} {horizontal} Lung Region"

    h1.remove(); h2.remove()
    return save_path_png, region

# -----------------------------------------------------------
# 📊 Tabular Risk Estimation
# -----------------------------------------------------------
def compute_tabular_risk_and_contrib(age, gender, smoking, family, egfr, kras, tp53):
    def clamp01(x): return float(min(max(x, 0.0), 1.0))
    age_term = clamp01((age - 40) / 40.0) if age else 0.0
    male_term = 1.0 if gender == "Male" else 0.0
    smoke_term = 1.0 if smoking == "Yes" else 0.0
    fam_term = 1.0 if family == "Yes" else 0.0
    egfr_term = clamp01((egfr or 0.0) / 5.0)
    kras_term = clamp01((kras or 0.0) / 5.0)
    tp53_term = clamp01((tp53 or 0.0) / 5.0)

    weights = {"Age": 0.25, "Male": 0.05, "Smoking": 0.25, "FamilyHx": 0.10, "EGFR": 0.10, "KRAS": 0.10, "TP53": 0.15}
    terms = {"Age": age_term, "Male": male_term, "Smoking": smoke_term, "FamilyHx": fam_term, "EGFR": egfr_term, "KRAS": kras_term, "TP53": tp53_term}
    contrib = {k: float(weights[k] * terms[k]) for k in weights}
    return clamp01(sum(contrib.values())), contrib

def save_contrib_plot(contrib_dict, out_png_path):
    items = sorted(contrib_dict.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*items)
    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, values, color="#5ed2ff")
    plt.title("Tabular Feature Contributions")
    plt.ylabel("Contribution (0..1)")
    plt.tight_layout()
    plt.savefig(out_png_path, dpi=150)
    plt.close()
    return out_png_path

# -----------------------------------------------------------
# 🌐 ROUTES
# -----------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

# ---------- Patient Registration ----------
@app.route("/register_patient", methods=["GET", "POST"])
def register_patient():
    if request.method == "GET":
        return render_template("patient_register.html")
    name = request.form.get("name", "").strip()
    age = request.form.get("age")
    gender = request.form.get("gender", "Female")
    address = request.form.get("address", "").strip()
    contact = request.form.get("contact", "").strip()

    try:
        age = int(age) if age else None
    except:
        age = None

    num, patient_code = next_patient_code()
    doc = {
        "patient_number": num,
        "patient_id": patient_code,
        "name": name,
        "age": age,
        "gender": gender,
        "address": address,
        "contact": contact,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    patients_col.insert_one(doc)
    return redirect(url_for("analyze"))

# ---------- Analyze (Image + Clinical + Genomic) ----------
@app.route("/analyze", methods=["GET", "POST"])
def analyze():

    # ---------- GET REQUEST ----------
    if request.method == "GET":
        pts = list(patients_col.find().sort([("patient_number", -1)]))
        return render_template("analyze.html", patients=pts)

    # ---------- File Check ----------
    if 'file' not in request.files or request.files['file'].filename == '':
        return redirect(url_for('analyze'))

    # ---------- Patient Fetch ----------
    patient_id = request.form.get("patient_id")
    patient = patients_col.find_one({"patient_id": patient_id})

    if not patient:
        return redirect(url_for("analyze"))

    # ---------- File Save ----------
    file = request.files['file']
    filename = secure_filename(file.filename)
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)

    # ---------- Safe Float ----------
    def _float(v, d=0.0):
        try:
            return float(v)
        except:
            return d

    # ---------- Clinical Data ----------
    age_val = patient.get("age")

    try:
        age = int(age_val) if age_val not in (None, "", "None") else None
    except:
        age = None

    gender = patient.get("gender", "N/A")
    smoking = request.form.get("smoking", "No")
    family = request.form.get("family", "No")

    # ---------- Genomic Data ----------
    egfr = _float(request.form.get("egfr", 0))
    kras = _float(request.form.get("kras", 0))
    tp53 = _float(request.form.get("tp53", 0))

    # ---------- Image Preprocessing ----------
    npz = np.load(upload_path)
    img = npz['arr_0'] if 'arr_0' in npz else npz

    # Extract original image properties BEFORE resizing
    original_height, original_width = img.shape
    image_resolution = f"{original_width}x{original_height}"
    image_dtype = str(img.dtype)

    # Resize for model
    img = cv2.resize(img, (224, 224))
    img3 = np.stack([img] * 3, axis=-1).astype(np.float32)

    tensor = transform(img3).unsqueeze(0).to(device).float()

    # ---------- Model Prediction ----------
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    normal_prob = probs[0].item()
    cancer_prob = probs[1].item()

    # ---------- Tabular Risk ----------
    tab_risk, contrib = compute_tabular_risk_and_contrib(
        age, gender, smoking, family, egfr, kras, tp53
    )

    result_text = (
        "🧬 Cancer Risk Detected (High)"
        if (cancer_prob >= 0.5 or tab_risk >= 0.5)
        else "✅ No Significant Cancer Risk Detected (Low)"
    )

    # ---------- GradCAM ----------
    gradcam_file = f"{filename}_gradcam.png"

    gradcam_path, lung_region = generate_gradcam_with_region(
        upload_path,
        os.path.join(app.config['RESULT_FOLDER'], gradcam_file)
    )

    shutil.copyfile(
        gradcam_path,
        os.path.join(STATIC_DIR, "results", gradcam_file)
    )

    # ---------- Contribution Plot ----------
    contrib_file = f"{filename}_tabular.png"

    save_contrib_plot(
        contrib,
        os.path.join(STATIC_DIR, "results", contrib_file)
    )

    # ---------- Case Info ----------
    case_num, case_code = next_case_code()

    insight = (
        f"Image model cancer probability: {cancer_prob*100:.2f}%. "
        f"Tabular risk: {tab_risk*100:.1f}%. "
        f"AI localized activity in {lung_region}."
    )

    # ---------- Save MongoDB ----------
    doc = {
        "case_number": case_num,
        "case_code": case_code,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "patient_id": patient_id,
        "patient_name": patient.get("name"),
        "patient_address": patient.get("address"),
        "age": age,
        "gender": gender,

        "image_filename": filename,
        "image_resolution": image_resolution,
        "image_dtype": image_dtype,

        "probs": {
            "normal_probability_percent": round(normal_prob * 100, 2),
            "cancer_probability_percent": round(cancer_prob * 100, 2)
        },

        "tabular_risk_percent": round(tab_risk * 100, 2),
        "tabular_contributions": contrib,

        "gradcam_path": "results/" + gradcam_file,
        "tabular_plot_path": "results/" + contrib_file,
        "lung_region": lung_region,

        "result_text": result_text,
        "insight_summary": insight
    }

    inserted = results_col.insert_one(doc)

    # ---------- Render Result ----------
    return render_template(
        "result.html",
        case_code=case_code,
        case_num=case_num,
        patient_name=patient.get("name"),
        patient_id=patient.get("patient_id"),
        patient_age=age if age is not None else "N/A",
        patient_gender=gender,
        patient_address=patient.get("address"),

        result_text=result_text,
        normal_prob=round(normal_prob * 100, 2),
        cancer_prob=round(cancer_prob * 100, 2),
        tabular_risk=round(tab_risk * 100, 1),

        insight=insight,
        lung_region=lung_region,

        gradcam_path="results/" + gradcam_file,
        contrib_path="results/" + contrib_file,

        case_id=str(inserted.inserted_id)
    )


# ---------- History ----------
@app.route("/history")
def history():
    docs = list(results_col.find().sort([("_id", -1)]).limit(200))
    return render_template("history.html", cases=docs)

# ---------- Case Detail ----------
@app.route("/case/<case_id>")
def case_detail(case_id):
    doc = results_col.find_one({"_id": ObjectId(case_id)})
    if not doc:
        abort(404)
    return render_template("case.html", case=doc)

# ---------- Delete Case ----------
@app.route("/delete/<case_id>")
def delete_case(case_id):
    results_col.delete_one({"_id": ObjectId(case_id)})
    return redirect(url_for("history"))

# ---------- Patient Search ----------
@app.route("/search_patient")
def search_patient():
    q = request.args.get("q", "").strip()
    patients = []
    if q:
        patients = list(patients_col.find({
            "$or": [{"name": {"$regex": q, "$options": "i"}}, {"patient_id": {"$regex": q, "$options": "i"}}]
        }).sort([("patient_number", -1)]))
    return render_template("patient_search.html", q=q, patients=patients)

@app.route("/patient/<patient_id>")
def patient_detail(patient_id):
    p = patients_col.find_one({"patient_id": patient_id})
    if not p:
        abort(404)
    cases = list(results_col.find({"patient_id": patient_id}).sort([("_id", -1)]))
    return render_template("patient_detail.html", patient=p, cases=cases)

# ---------- Separate Save Route ----------
# ---------- Save Patient and Redirect to Dashboard ----------
@app.route("/save_patient", methods=["POST"])
def save_patient():
    """Save patient data and show confirmation."""
    name = request.form.get("name", "").strip()
    age = request.form.get("age")
    gender = request.form.get("gender", "Female")
    address = request.form.get("address", "").strip()
    contact = request.form.get("contact", "").strip()

    try:
        age = int(age) if age else None
    except:
        age = None

    num, patient_code = next_patient_code()
    doc = {
        "patient_number": num,
        "patient_id": patient_code,
        "name": name,
        "age": age,
        "gender": gender,
        "address": address,
        "contact": contact,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    patients_col.insert_one(doc)
    print(f"✅ Registered new patient: {name} ({patient_code})")

    # Show a success message page before redirect
    return render_template("success.html", 
                           message=f"✅ Patient record for {name} saved successfully!",
                           redirect_url=url_for("index"))

# ---------- PDF Export ----------
@app.route('/download_pdf/<string:case_id>')
def download_pdf(case_id):
    try:
        case = results_col.find_one({"_id": ObjectId(case_id)})
        if not case:
            abort(404)

        # Render the case template for PDF mode (light theme, no buttons)
        rendered_html = render_template("case.html", case=case, pdf_mode=True)

        # Replace /static/ URLs with absolute paths (wkhtmltopdf needs them)
        base_path = os.path.abspath(STATIC_DIR)
        base_path_url = base_path.replace("\\", "/")
        rendered_html = rendered_html.replace('/static/', f'file:///{base_path_url}/')

        # Create reports directory if missing
        pdf_dir = os.path.join(STATIC_DIR, "reports")
        os.makedirs(pdf_dir, exist_ok=True)

        pdf_filename = f"{case.get('case_code', 'Case_Report')}.pdf"
        pdf_path = os.path.join(pdf_dir, pdf_filename)

        # wkhtmltopdf executable path (Windows)
        wkhtml_path = r"C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe"
        config = pdfkit.configuration(wkhtmltopdf=wkhtml_path)

        # 🟢 High-resolution PDF rendering with sharp images
        pdfkit.from_string(
            rendered_html,
            pdf_path,
            configuration=config,
            options={
                "enable-local-file-access": "",
                "encoding": "UTF-8",
                "dpi": "600",                # Higher print density
                "image-dpi": "600",          # Sharper images
                "image-quality": "100",      # Preserve quality
                "zoom": "1.5",               # Enlarges slightly for better text rendering
                "page-size": "A4",
                "margin-top": "10mm",
                "margin-bottom": "10mm",
                "quiet": ""
            }
        )

        return send_file(pdf_path, as_attachment=True)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"<h3 style='color:red'>🚨 PDF Generation Failed:</h3><pre>{e}</pre>", 500






@app.route("/home")
def home():
    return redirect(url_for('index'))



# -----------------------------------------------------------
# 🚀 Run Flask
# -----------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
