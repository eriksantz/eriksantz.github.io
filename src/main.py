import argparse
from datetime import datetime
from pathlib import Path
import re

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "data" / "rosto.jpg"
OUTPUT_PATH = BASE_DIR / "data" / "resultado.jpg"
REFERENCE_DIR = BASE_DIR / "data" / "referencias"
FACE_SIZE = (160, 160)
MATCH_THRESHOLD = 75


def load_face_cascade():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        raise RuntimeError("Não foi possível carregar o classificador facial do OpenCV.")
    return face_cascade


def prepare_face(face):
    resized = cv2.resize(face, FACE_SIZE)
    return cv2.equalizeHist(resized)


def load_references():
    images = []
    names = []
    if not REFERENCE_DIR.exists():
        return images, names

    image_extensions = {".jpg", ".jpeg", ".png"}
    for path in sorted(REFERENCE_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in image_extensions:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Aviso: referência inválida ignorada: {path}")
            continue
        images.append(prepare_face(image))
        names.append(path.parent.name)
    return images, names


def train_recognizer():
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "Reconhecimento facial indisponível. Instale as dependências com "
            "'pip install -r requirements.txt'."
        )

    images, names = load_references()
    if not images:
        return None, []

    labels_by_name = {name: index for index, name in enumerate(sorted(set(names)))}
    labels = np.array([labels_by_name[name] for name in names], dtype=np.int32)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, labels)
    names_by_label = [
        name for name, _ in sorted(labels_by_name.items(), key=lambda item: item[1])
    ]
    return recognizer, names_by_label


def safe_label(label):
    cleaned = re.sub(r"[^\w-]+", "_", label, flags=re.UNICODE).strip("_-")
    if not cleaned:
        raise ValueError("O nome de referência precisa conter letras ou números.")
    return cleaned


def get_enrollment_labels(face_count, enrollment_label):
    import tkinter as tk
    from tkinter import messagebox, simpledialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    labels = []
    try:
        for index in range(face_count):
            while True:
                entered_label = simpledialog.askstring(
                    "Cadastrar pessoa",
                    f"Nome para o rosto {index + 1} (veja o número na webcam):",
                    initialvalue=enrollment_label if face_count == 1 else "",
                    parent=root,
                )
                if entered_label is None:
                    return None
                try:
                    labels.append(safe_label(entered_label.strip()))
                    break
                except ValueError as error:
                    messagebox.showerror("Nome inválido", str(error), parent=root)
        return labels
    finally:
        root.destroy()


def run_webcam(camera_index, enrollment_label):
    face_cascade = load_face_cascade()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Não foi possível abrir a câmera {camera_index}. "
            "Verifique se ela está conectada e disponível."
        )

    try:
        recognizer, names_by_label = train_recognizer()
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Não foi possível ler imagens da webcam.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            face_crops = []
            for face_index, (x, y, width, height) in enumerate(faces, start=1):
                face = prepare_face(gray[y : y + height, x : x + width])
                face_crops.append((x, y, width, height, face))

                if recognizer is None:
                    label = "Sem referencias"
                    color = (0, 200, 255)
                else:
                    predicted_label, distance = recognizer.predict(face)
                    if distance <= MATCH_THRESHOLD:
                        label = f"{names_by_label[predicted_label]} ({distance:.0f})"
                        color = (0, 255, 0)
                    else:
                        label = f"Desconhecido ({distance:.0f})"
                        color = (0, 165, 255)

                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(
                    frame,
                    f"{face_index}: {label}",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                "Q: sair | S: cadastrar rostos",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Webcam - Comparacao facial", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("s"):
                if not face_crops:
                    print("Nenhum rosto detectado para salvar.")
                    continue

                labels = get_enrollment_labels(len(face_crops), enrollment_label)
                if labels is None:
                    continue
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                for index, ((_, _, _, _, face), label) in enumerate(
                    zip(face_crops, labels), start=1
                ):
                    label_dir = REFERENCE_DIR / label
                    label_dir.mkdir(parents=True, exist_ok=True)
                    image_path = label_dir / f"{timestamp}_{index}.jpg"
                    if not cv2.imwrite(str(image_path), face):
                        raise RuntimeError(
                            f"Não foi possível salvar a referência: {image_path}"
                        )
                    print(f"Referência salva localmente: {image_path}")
                recognizer, names_by_label = train_recognizer()
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run_image_detection():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Coloque uma imagem com rostos em '{IMAGE_PATH}' antes de rodar."
        )

    face_cascade = load_face_cascade()
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise RuntimeError(f"Não foi possível ler o arquivo de imagem: {IMAGE_PATH}")

    max_width = 900
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    print(f"Rostos detectados: {len(faces)}")

    for index, (x, y, width, height) in enumerate(faces, start=1):
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"Rosto {index}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    if not cv2.imwrite(str(OUTPUT_PATH), image):
        raise RuntimeError(f"Não foi possível salvar a imagem processada: {OUTPUT_PATH}")
    print(f"Imagem processada salva em: {OUTPUT_PATH}")

    cv2.imshow("Deteccao Facial - Pressione qualquer tecla para sair", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detecção e comparação facial local.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--webcam",
        action="store_true",
        help="Abre a webcam (padrão).",
    )
    mode.add_argument(
        "--image",
        action="store_true",
        help="Detecta rostos na imagem data/rosto.jpg.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice da câmera (padrão: 0).",
    )
    parser.add_argument(
        "--enroll",
        metavar="NOME",
        type=safe_label,
        help="Nome local associado aos rostos salvos com a tecla S.",
    )
    args = parser.parse_args()

    if args.enroll and args.image:
        parser.error("--enroll não pode ser usado junto com --image.")

    if args.image:
        run_image_detection()
    else:
        run_webcam(args.camera, args.enroll)


if __name__ == "__main__":
    main()
