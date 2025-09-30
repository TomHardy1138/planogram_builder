import typing

def process_detections(detections) -> typing.List[int]:
    """
    Process raw detections to include class names.

    Args:
        detections (List[dict]): Raw detections from the model.

    Returns:
        List[dict]: Processed detections with class names.
    """
    processed = []
    for det in detections:
        processed.extend(list(map(int, det)))
    
    return processed