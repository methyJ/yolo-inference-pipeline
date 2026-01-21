import tensorflow as tf

def yolo_boxes_to_corners(box_xy, box_wh):
    box_mins = box_xy - (box_wh / 2.)
    box_maxes = box_xy + (box_wh / 2.)
    return tf.keras.backend.concatenate([
        box_mins[..., 1:2],
        box_mins[..., 0:1],
        box_maxes[..., 1:2],
        box_maxes[..., 0:1],
    ])

def scale_boxes(boxes, image_shape):
    image_shape = tf.cast(image_shape, tf.float32)
    height = image_shape[0]
    width = image_shape[1]
    image_dims = tf.reshape(tf.stack([height, width, height, width]), [1, 4])
    return boxes * image_dims
