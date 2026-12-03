# ======================================================
# WEB PAGE —  python app.py   then open http://127.0.0.1:5000
# ======================================================

import os
import tempfile

from flask import Flask, request, jsonify, send_from_directory

import workflow

app = Flask(__name__)


@app.get("/")
def page():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "index.html")


@app.post("/check")
def check():
    image_path = ""
    image = request.files.get("image")
    if image and image.filename:
        suffix = os.path.splitext(image.filename)[1].lower()
        handle, image_path = tempfile.mkstemp(suffix=suffix)
        os.close(handle)
        image.save(image_path)
    try:
        result = workflow.run(request.form.get("text", ""), image_path)
    finally:
        if image_path:
            os.remove(image_path)
    return jsonify({"verdict": result.verdict, "card": workflow.card(result)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
