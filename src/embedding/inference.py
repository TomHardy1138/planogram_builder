import os
import typing

import open_clip
import PIL.Image as Image
import torch


def load_model(
    model_name: str = "ViT-B-32", pretrained: str = "openai", device: str = "cuda"
) -> open_clip.CLIP:
    """
    Загрузка CLIP модели из библиотеки OpenCLIP.

    Args:
        model_name (str): Архитектура энкодера CLIP.
        pretrained (str): Обученные веса.
        device (str): Устройство для вычислений.

    Returns:
        open_clip.CLIP: Loaded OpenCLIP model.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device)
    return model, preprocess


def run_embedding_inference(
    model: open_clip.CLIP,
    preprocess: typing.Callable,
    image: Image,
    normalize: bool = True,
    device: str = "cuda",
) -> typing.List[float]:
    """
    Запуск модели CLIP на конкретном изображении.

    Args:
        model (open_clip.CLIP): Предварительно загруженная модель.
        image (Image): Изображение в формате Pillow.
        normalize (bool): Нормализация вектора признаков.
        device (str): Устройство для вычислений.

    Returns:
        List[float]: Вектор признаков изображения.
    """
    image = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image)
        if normalize:
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return image_features[0].cpu().tolist()


if __name__ == "__main__":
    model, preprocess = load_model()
    image_path = r"D:\work\Projects\IR#3\planogram_builder\test.jpg"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")

    image = Image.open(image_path).convert("RGB")
    features = run_embedding_inference(model, preprocess, image)
    print(features)
