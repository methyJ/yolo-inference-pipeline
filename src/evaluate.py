import tensorflow as tf

from src.yolo_filter import yolo_filter_boxes
from src.nonmax_suppression import yolo_non_max_suppression
from src.utils import yolo_boxes_to_corners, scale_boxes

def yolo_eval(yolo_outputs, image_shape=(720, 1280), max_boxes=10, score_threshold=.6, iou_threshold=.5):

    box_xy, box_wh, box_confidence, box_class_probs = yolo_outputs

    boxes = yolo_boxes_to_corners(box_xy, box_wh)

    scores, boxes, classes = yolo_filter_boxes(
        boxes,
        box_confidence,
        box_class_probs,
        threshold=score_threshold
    )

    boxes = scale_boxes(boxes, tf.constant(image_shape, dtype=tf.float32))
    scores, boxes, classes = yolo_non_max_suppression(
        scores,
        boxes,
        classes,
        max_boxes=max_boxes,
        iou_threshold=iou_threshold
    )

    return scores, boxes, classes
