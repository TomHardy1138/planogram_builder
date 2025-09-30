import os
import typing

import PIL.Image as Image
from ultralytics import YOLO

from src.utils import process_detections


def load_model(model_path: str, device: str = "cuda") -> YOLO:
    """
    Load a YOLO model from the specified path.

    Args:
        model_path (str): Path to the YOLO model file.
        device (str): Device to load the model onto.
    Returns:
        YOLO: Loaded YOLO model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    model = YOLO(model_path).to(device)
    return model


def run_detector_inference(
    model: YOLO, image: Image, conf_threshold: float = 0.25
) -> typing.List[dict]:
    """
    Запуск модели YOLO на конкретном изображении.

    Args:
        model (YOLO): Предварительно загруженная модель.
        image (Image): Изображение в формате Pillow.
        conf_threshold (float): порог для скоров.

    Returns:
        List[dict]: Список детекций со скорами.
    """
    results = model.predict(source=image, conf=conf_threshold)

    detections = []
    for result in results:
        for box in result.boxes:
            
            detections.append(
                {
                    "bbox": process_detections(box.xyxy.tolist()), # Bounding box coordinates
                    "confidence": box.conf.item(),  # Confidence score
                    "class": int(box.cls.item()),  # Class ID
                }
            )

    return detections


if __name__ == "__main__":
    model_path = r"D:\work\Projects\IR#3\planogram_builder\goods_detection.pt"
    image_path = r"D:\work\Projects\IR#3\planogram_builder\test.jpg"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")

    model = load_model(model_path)
    image = Image.open(image_path)
    detections = run_detector_inference(model, image, conf_threshold=0.3)

    for det in detections:
        print(det)
