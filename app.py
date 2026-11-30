from datetime import datetime
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from src.main import (
    OUTPUT_PATH,
    REFERENCE_DIR,
    load_face_cascade,
    prepare_face,
    safe_label,
    train_recognizer,
)

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

_face_cascade = None
_recognizer_signature = None
_recognizer = None
_names_by_label = []


def get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        _face_cascade = load_face_cascade()
    return _face_cascade


def get_recognizer():
    global _recognizer_signature, _recognizer, _names_by_label
    files = (
        sorted(
            path
            for path in REFERENCE_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if REFERENCE_DIR.exists()
        else []
    )
    signature = tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files
    )
    if signature != _recognizer_signature:
        _recognizer, _names_by_label = train_recognizer()
        _recognizer_signature = signature
    return _recognizer, _names_by_label


def decode_image(image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Não foi possível ler a imagem. Use um arquivo JPG ou PNG.")
    return image


def analyze_image(image, tolerance):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = get_face_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    recognizer, names_by_label = get_recognizer()
    faces = []

    for x, y, width, height in detections:
        face = prepare_face(gray[y : y + height, x : x + width])
        name = None
        distance = None
        if recognizer is not None:
            predicted_label, raw_distance = recognizer.predict(face)
            distance = round(float(raw_distance), 1)
            if raw_distance <= tolerance:
                name = names_by_label[predicted_label]
        faces.append(
            {
                "box": [int(x), int(y), int(width), int(height)],
                "name": name,
                "distance": distance,
            }
        )
    return faces


def get_tolerance():
    try:
        tolerance = float(request.args.get("tolerance", "75"))
    except ValueError:
        raise ValueError("A tolerância precisa ser um número entre 30 e 100.")
    if not 30 <= tolerance <= 100:
        raise ValueError("A tolerância precisa estar entre 30 e 100.")
    return tolerance


def error_response(message, status):
    return jsonify({"error": message}), status


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return error_response("A imagem excede o limite de 12 MB.", 413)


@app.get("/")
def index():
    return send_file(BASE_DIR / "index.html")


@app.get("/api/people")
def list_people():
    people = []
    if REFERENCE_DIR.exists():
        for person_dir in sorted(path for path in REFERENCE_DIR.iterdir() if path.is_dir()):
            sample_count = sum(
                1
                for path in person_dir.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            people.append({"name": person_dir.name, "samples": sample_count})
    return jsonify({"people": people})


@app.post("/api/analyze")
def analyze():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return error_response("Escolha uma imagem para analisar.", 400)
    try:
        tolerance = get_tolerance()
        image = decode_image(uploaded.read())
        faces = analyze_image(image, tolerance)
    except ValueError as error:
        return error_response(str(error), 400)

    result = {"faces": faces}
    if request.form.get("save_result") == "true":
        annotated = image.copy()
        for face in faces:
            x, y, width, height = face["box"]
            matched = face["name"] is not None
            color = (42, 155, 91) if matched else (48, 91, 190)
            if face["distance"] is None:
                label = "Sem referencias"
            elif matched:
                label = f"{face['name']} - {face['distance']:.1f}"
            else:
                label = f"Nao cadastrado - {face['distance']:.1f}"
            cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
            cv2.putText(
                annotated,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(OUTPUT_PATH), annotated):
            return error_response("Não foi possível salvar a imagem processada.", 500)
        result["result_url"] = "/api/result"
    return jsonify(result)


@app.get("/api/result")
def download_result():
    if not OUTPUT_PATH.is_file():
        return error_response("Ainda não há uma imagem processada para baixar.", 404)
    return send_file(
        OUTPUT_PATH,
        mimetype="image/jpeg",
        as_attachment=True,
        download_name="resultado.jpg",
    )


@app.post("/api/people")
def enroll_person():
    name = request.form.get("name", "").strip()
    if not name or len(name) > 40:
        return error_response("Informe um nome com até 40 caracteres.", 400)
    if request.form.get("authorized") != "true":
        return error_response("É necessária a autorização do participante.", 400)
    images = request.files.getlist("images")
    if not 3 <= len(images) <= 10:
        return error_response("Envie de 3 a 10 capturas para o cadastro.", 400)

    try:
        label = safe_label(name)
        cascade = get_face_cascade()
        samples = []
        for uploaded in images:
            image = decode_image(uploaded.read())
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detections = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            if len(detections) != 1:
                return error_response(
                    "Cada captura precisa mostrar exatamente um rosto. Tente novamente.",
                    400,
                )
            x, y, width, height = detections[0]
            samples.append(prepare_face(gray[y : y + height, x : x + width]))
    except ValueError as error:
        return error_response(str(error), 400)

    person_dir = REFERENCE_DIR / label
    person_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for index, sample in enumerate(samples, start=1):
        image_path = person_dir / f"{timestamp}_{uuid4().hex}_{index}.jpg"
        if not cv2.imwrite(str(image_path), sample):
            return error_response("Não foi possível salvar as capturas.", 500)

    global _recognizer_signature
    _recognizer_signature = None
    return jsonify({"name": label, "samples": len(samples)}), 201


@app.delete("/api/people/<name>")
def delete_person(name):
    reference_root = REFERENCE_DIR.resolve()
    person_dir = (reference_root / name).resolve()
    if (
        person_dir == reference_root
        or person_dir.parent != reference_root
        or not person_dir.is_dir()
    ):
        return error_response("Cadastro não encontrado.", 404)
    for path in person_dir.iterdir():
        if path.is_file():
            path.unlink()
    person_dir.rmdir()
    global _recognizer_signature
    _recognizer_signature = None
    return jsonify({"deleted": name})


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
