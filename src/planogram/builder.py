from src.detection import run_detector_inference, load_model as load_detector_model
from src.embedding import run_embedding_inference, load_model as load_embedding_model
from src.utils import assign_shelves

import PIL.Image as Image
import os

NUM_SHELVES = 6

class PlanogrammBuilder:
    def __init__(self, detector_model_path, device='cuda'):
        self.detector_model = load_detector_model(detector_model_path, device)
        self.embedding_model, self.embedding_preprocessing = load_embedding_model(device=device)
        self.device = device
        
    def get_planogram(self, image, detection_threshold=0.5):
        detections = run_detector_inference(self.detector_model, image, detection_threshold)
        
        bboxes = [d['bbox'] for d in detections]

        if not bboxes:
            return []
        
        order = assign_shelves(bboxes, NUM_SHELVES)
        
        planogram = []
        for rack_id, dets in order.items():
            for det_idx in dets:
                det = detections[det_idx]
                bbox = det['bbox']
                cropped_img = image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
                embedding = run_embedding_inference(self.embedding_model, self.embedding_preprocessing, cropped_img, self.device)
                planogram.append({
                    'rack_id': rack_id,
                    'bbox': bbox,
                    'class': det['class'],
                    'confidence': det['confidence'],
                    'embedding': embedding,
                    'crop': cropped_img,
                })

        return planogram
    
    def visualize_planogram(self, image_path, planogram, output_path):
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        image = Image.open(image_path).convert("RGB")
        
        planogram = self.get_planogram(image)
        
        for idx, p in enumerate(planogram):
            print(idx, p['bbox'], p['class'], p['confidence'], p['embedding'][:3])
            if idx % 10 == 0:
                import cv2
                import numpy as np
                img = np.asarray(p['crop']).copy()
                cv2.putText(img, f"{p['confidence']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.imshow('crop', img[..., ::-1]); cv2.waitKey(0)
                cv2.destroyAllWindows()
        

if __name__ == "__main__":
    model_path = r"D:\work\Projects\IR#3\planogram_builder\goods_detection.pt"
    image_path = r"D:\work\Projects\IR#3\planogram_builder\test.jpg"
    output_path = r"D:\work\Projects\IR#3\planogram_builder\output.jpg"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at {image_path}")

    builder = PlanogrammBuilder(model_path, device='cuda')
    image = Image.open(image_path).convert("RGB")
    planogram = builder.get_planogram(image, detection_threshold=0.3)
    # builder.visualize_planogram(image_path, planogram, output_path)
    
    import cv2
    import numpy as np
    img = np.asarray(image).copy()
    
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)
    ]
    
    for p in planogram:
        print(p['rack_id'], p['bbox'], p['class'], p['confidence'])

        cv2.rectangle(
            img,
            (int(p['bbox'][0]), int(p['bbox'][1])),
            (int(p['bbox'][2]), int(p['bbox'][3])),
            colors[p['rack_id'] - 1],
            2
        )
    img = cv2.resize(img, (800, 600))
    cv2.imshow('planogram', img[..., ::-1]); cv2.waitKey(0)
    cv2.destroyAllWindows()
        
        
        
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    import numpy as np

    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    import numpy as np
    from PIL import Image

    def plot_planogram_sorted(items, num_shelves, shelf_width=10, img_size=(60, 60), padding=0.1):
        """
        items: list of dicts {"shelf_num": int, "crop": PIL.Image.Image, "xmin": float}
        num_shelves: int – количество полок
        shelf_width: int – ширина стеллажа в единицах (для распределения товаров)
        img_size: tuple – размер изображений товаров
        padding: float – отступ рамки вокруг картинки
        """
        fig, ax = plt.subplots(figsize=(shelf_width, num_shelves * 2))
        ax.set_xlim(0, shelf_width)
        ax.set_ylim(0, num_shelves)
        ax.axis("off")

        # Группируем товары по полкам
        shelves = {i+1: [] for i in range(num_shelves)}
        for item in items:
            img_resized = item["crop"].resize(img_size)
            shelves[item["rack_id"]].append({"img": img_resized, "xmin": item["bbox"][0]})

        # Рисуем полки и товары
        for shelf_idx in range(1, num_shelves+1):
            y = shelf_idx - 0.5  # инвертируем по Y: нижняя полка y=0.5, верхняя y=num_shelves-0.5

            # Линия полки
            ax.hlines(y, xmin=0, xmax=shelf_width, colors="black", linewidth=2)

            products = shelves[shelf_idx]
            if len(products) == 0:
                continue

            # Сортировка по xmin
            products_sorted = sorted(products, key=lambda x: x["xmin"])

            # Равномерное распределение по ширине полки
            n = len(products_sorted)
            x_positions = np.linspace(0.5, shelf_width - 0.5, n)
            for x, item_dict in zip(x_positions, products_sorted):
                imagebox = OffsetImage(item_dict["img"], zoom=1.0)
                ab = AnnotationBbox(imagebox, (x, y + 0.5), frameon=True, pad=padding)
                ax.add_artist(ab)

        # Рамка стеллажа
        ax.add_patch(plt.Rectangle((0, 0), shelf_width, num_shelves, fill=False, edgecolor="black", linewidth=3))

        plt.show()
        fig.savefig('res.png')
        
    plot_planogram_sorted(planogram, NUM_SHELVES, shelf_width=10)