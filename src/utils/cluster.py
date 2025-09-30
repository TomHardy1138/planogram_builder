import numpy as np
from sklearn.cluster import KMeans


def assign_shelves(boxes, num_shelves):
    """
    Кластеризация товаров по полкам.
    
    boxes : list of (x_min, y_min, x_max, y_max)
    num_shelves : int – количество полок
    
    return: dict {shelf_idx: [индексы товаров]}
    """
    # Берём центр по Y для каждого бокса
    centers_y = np.array([ (y_min + y_max) / 2 for (_, y_min, _, y_max) in boxes ]).reshape(-1, 1)

    # Кластеризация по Y
    kmeans = KMeans(n_clusters=num_shelves, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(centers_y)

    # Чтобы полки шли сверху вниз, сортируем по среднему Y
    cluster_order = np.argsort(kmeans.cluster_centers_.ravel())[::-1]
    shelf_map = {old: new+1 for new, old in enumerate(cluster_order)}

    # Собираем товары по полкам
    shelves = {i+1: [] for i in range(num_shelves)}
    for idx, label in enumerate(labels):
        shelves[shelf_map[label]].append(idx)

    return shelves