from mrcnn.config import Config

class BDDConfig(Config):
    NAME = "bdd100k_accident"  # Name used for logs and checkpoints

    GPU_COUNT = 1
    IMAGES_PER_GPU = 1         

    NUM_CLASSES = 1 + 3        # background + classes(person,car,truck)

    STEPS_PER_EPOCH = 128
    VALIDATION_STEPS = 128

    DETECTION_MIN_CONFIDENCE = 0.6
    TRAIN_BN = False

    BACKBONE = "resnet50"
    GRADIENT_CLIP_NORM = 5.0


    IMAGE_MIN_DIM = 512
    IMAGE_MAX_DIM = 512
    IMAGE_META_SIZE = 16      # Must match actual metadata vector size

    RPN_ANCHOR_SCALES = (32, 64, 128, 256, 512)
    TRAIN_ROIS_PER_IMAGE = 200
    MAX_GT_INSTANCES = 50
    POST_NMS_ROIS_INFERENCE = 1000
    POST_NMS_ROIS_TRAINING = 2000
