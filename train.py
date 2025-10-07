from detectron2.utils.logger import setup_logger
import pickle
from utils import *
from custom_augmentation import *
from dataset_preparation import register_dataset

# Initialize parameters for detectron 2
setup_logger()

# You can find the models in (https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md)
config_file_path = "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"
checkpoint_path = "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"
# config_file_path = "COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml"
# checkpoint_path = "COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml"

output_dir = "./output/Car_parts_detection"
num_class = 27
img_size = 640

# coco_instance or labelme
dataset_type = "labelme"

classes = ["B bumper", "B glass", "BL door", "BL light", "BR door", "BR light",
           "F bumper", "F glass", "FL door", "FL light", "FR door", "FR light", "Hood",
           "L mirror", "R mirror", "Tailgate", "Wheel", "BL wing", "FL wing", "BR window"
    , "FR window", "BL window", "FL window", "BR wing", "FR wing", "R sills", "L sills"]

device = "cuda"

dataset_path = "./datasets/labelme_annotation/"
# img_path = "./datasets/semseg/"

train_dataset_name = "train"

val_dataset_name = "val"

cfg_save_path = "./mask_rcnn_cfg.pickle"

# Dataset preparation and registration
dataset_dicts, val_dataset, microcontroller_metadata = register_dataset(dataset_path, train_dataset_name,
                                                                        val_dataset_name, dataset_type, classes)


####################################
##### Train on custom dataset  #####
####################################

def main():
    cfg = train_cfg(config_file_path, checkpoint_path, train_dataset_name, val_dataset_name, num_class, device,
                    output_dir, img_size)

    with open(cfg_save_path, "wb") as f:
        pickle.dump(cfg, f)

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # Training with default trainer of detectron2
    # trainer = DefaultTrainer(cfg)

    # Training with custom trainer, augmentation and evaluation
    trainer = AugTrainer(cfg)
    # trainer.build_evaluator(cfg, dataset_name=val_dataset_name)

    trainer.resume_or_load(resume=False)

    trainer.train()


if __name__ == "__main__":
    main()
