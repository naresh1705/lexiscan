from flask import Flask, request, jsonify
import pytesseract
from pdf2image import convert_from_path
from transformers import pipeline

# connect tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)

# load trained model
ner = pipeline(
    "ner",
    model="lexiscan_bert_model",
    tokenizer="lexiscan_bert_model",
    aggregation_strategy="simple"
)

def extract_text_from_pdf(pdf_file):

    images = convert_from_path(pdf_file)

    text = ""

    for img in images:
        text += pytesseract.image_to_string(img)

    return text


@app.route("/extract", methods=["POST"])
def extract():

    file = request.files["file"]

    text = extract_text_from_pdf(file)

    results = ner(text)

    entities = {}

    for r in results:

        label = r["entity_group"]
        word = r["word"]

        entities.setdefault(label, []).append(word)

    return jsonify(entities)


if __name__ == "__main__":
    app.run(debug=True)