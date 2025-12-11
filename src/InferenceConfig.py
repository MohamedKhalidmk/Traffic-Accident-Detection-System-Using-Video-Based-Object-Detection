from mrcnn.config import Config

class InferenceConfig(Config):
    NAME = "bdd100k_accident_infer"
    
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1

    NUM_CLASSES = 1 + 3  # BG + person, car, truck
    DETECTION_MIN_CONFIDENCE = 0.7  # match training

    BACKBONE = "resnet50"
    IMAGE_MIN_DIM = 512
    IMAGE_MAX_DIM = 512
    IMAGE_META_SIZE = 16

    RPN_ANCHOR_SCALES = (32, 64, 128, 256, 512)
    POST_NMS_ROIS_INFERENCE = 1000
