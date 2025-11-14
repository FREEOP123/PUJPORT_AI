from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import os
import torch

# --- Config ---
UPLOAD_FOLDER = 'static/uploads'
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load finetuned model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = BlipProcessor.from_pretrained("./blip_finetuned")
model = BlipForConditionalGeneration.from_pretrained("./blip_finetuned")
model.to(device)
model.eval()

print("🔍 Model loaded from:", model.config._name_or_path)

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    filename = None
    if request.method == "POST":
        file = request.files["image"]
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            try:
                image = Image.open(filepath).convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to(device)
                with torch.no_grad():
                    output = model.generate(**inputs)
                caption = processor.tokenizer.decode(output[0], skip_special_tokens=True)
            except Exception as e:
                caption = f"❌ ไม่สามารถวิเคราะห์ภาพได้: {e}"

    return render_template("index.html", caption=caption, filename=filename)

if __name__ == "__main__":
    app.run(port=5000)


