import pickle
import os
from detectron2.engine import DefaultPredictor


###########################################################
############ Model configuration for detection ############
###########################################################
def model_cfg():
    cfg_save_path = "../car_parts_detection_cfg.pickle"

    with open(cfg_save_path, "rb") as f:
        cfg = pickle.load(f)

    cfg.OUTPUT_DIR = "../output"
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = (
        0.70  # set the testing threshold for this model
    )

    # create a predictor
    predictor = DefaultPredictor(cfg)

    return predictor
