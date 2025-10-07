from detectron2.utils.logger import setup_logger
from pathlib import Path
# import some common detectron2 utilities
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog

from utils import *

setup_logger()
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


def get_data_dicts(directory, classes):
    dataset_dicts = []
    for idx, filename in enumerate([file for file in os.listdir(directory) if file.endswith('.json')]):
        json_file = os.path.join(directory, filename)
        with open(json_file) as f:
            img_anns = json.load(f)

        record = {}

        filename = os.path.join(directory, img_anns["imagePath"])
        height, width = cv2.imread(filename).shape[:2]

        record["file_name"] = filename
        record["image_id"] = idx
        record["height"] = height
        record["width"] = width

        annos = img_anns["shapes"]
        objs = []
        for anno in annos:
            px = [a[0] for a in anno['points']]  # x coord
            py = [a[1] for a in anno['points']]  # y-coord
            poly = [(x, y) for x, y in zip(px, py)]  # poly for segmentation
            poly = [p for x in poly for p in x]

            obj = {
                "bbox": [np.min(px), np.min(py), np.max(px), np.max(py)],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": [poly],
                "category_id": classes.index(anno['label']),
                "iscrowd": 0
            }
            objs.append(obj)
        record["annotations"] = objs
        dataset_dicts.append(record)
    return dataset_dicts


classes = ["B bumper", "B glass", "BL door", "BL light", "BR door", "BR light",
           "F bumper", "F glass", "FL door", "FL light", "FR door", "FR light", "Hood",
           "L mirror", "R mirror", "Tailgate", "Wheel", "BL wing", "FL wing", "BR window"
    , "FR window", "BL window", "FL window", "BR wing", "FR wing", "R sills", "L sills"]

data_path = './datasets/'

for d in ["train", "val", "test"]:
    DatasetCatalog.register(
        "category_" + d,
        lambda d=d: get_data_dicts(data_path + d, classes)
    )
    MetadataCatalog.get("category_" + d).set(thing_classes=classes)
    dataset_dicts = get_data_dicts(data_path + d, classes)

microcontroller_metadata = MetadataCatalog.get("category_train")


cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"))
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 27


cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "02-11-2022/model_final.pth")
# cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final_mask2former.pth")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
predictor = DefaultPredictor(cfg)

# test_dataset = data_path+'val/'
test_dataset = Path(data_path+'val/')

on_image(test_dataset, predictor, microcontroller_metadata)
