# Custom Detectron2 Semantic Segmentation Pipeline
This repository contains a custom training pipeline for semantic segmentation using Detectron2, including dataset preparation, augmentation, evaluation, and training customization.

## Project Structure
```
├── create_train_val_test_dataset.py   # Split dataset + data augmentation
├── custom_augmentation.py             # Custom augmentations & Detectron2 trainer/evaluator
├── dataset_preparation.py             # Dataset registration (Labelme or COCO format)
├── labelme2coco.py                    # Convert Labelme annotations to COCO format
├── resize_images.py                   # Resize and pad images to fixed size
├── utils.py                           # Helper functions (required by other scripts)
├── datasets/
│   ├── total/
│   │   ├── images/
│   │   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
└── OUTPUT/                            # Model checkpoints & evaluation metrics
```

## Dependencies
``pip install detectron2==0.6
pip install opencv-python scikit-learn numpy pandas pycocotools imgviz labelme``

[//]: # (Write as warning)
> You must have CUDA + PyTorch properly configured before installing Detectron2.

## Dataset Preparation
### Labelme to COCO conversion
Convert Labelme-format annotations (.json per image) into COCO-style datasets:

```python labelme2coco.py ./datasets/total/labels ./datasets/total/coco_format --labels labels.txt```

This creates:
```
./datasets/total/coco_format/
│
├── JPEGImages/
├── Visualization/
└── annotations.json
```
###  Data Splitting and Augmentation
Use ```create_train_val_test_dataset.py``` to automatically:
* Split images into train, val, and test (≈80/10/10)
* Apply geometric & photometric augmentations
* Export in Labelme-style augmented annotations

```python create_train_val_test_dataset.py```

Augmentations used:
* Random brightness, contrast, saturation
* Random rotation (±10°)
* Random crop (40%)
* Labelme-compatible export (with base64-encoded image)

### Dataset Registration

```dataset_preparation.py``` registers datasets in Detectron2 using either Labelme or COCO format:

```aiignore
from dataset_preparation import register_dataset

classes = ["B bumper", "F bumper", "Hood", "Wheel", "Tailgate", ...]
register_dataset(
    dataset_path="./datasets/total/",
    train_dataset_name="train",
    val_dataset_name="val",
    dataset_type="labelme",
    classes=classes
)
```

### Custom Training and Evaluation
The file ```custom_augmentation.py``` defines a custom trainer and MAP + IOU evaluator integrated with Detectron2.

Features:
* Weighted metrics per class
* IOU-based confusion matrix
* Automatic CSV logging (results_*.csv, confusion_matrix_*.csv)
* Custom data mapper with on-the-fly augmentations

Example usage:
```aiignore
from detectron2.config import get_cfg
from custom_augmentation import AugTrainer

cfg = get_cfg()
cfg.merge_from_file("path/to/config.yaml")
cfg.OUTPUT_DIR = "./OUTPUT"

trainer = AugTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
```

### Evaluation Metrics
After training, results are stored as:

```aiignore
OUTPUT/
├── results_<iteration>.csv
├── confusion_matrix_<iteration>.csv
└── model_final.pth
```

Each evaluation reports:
* Precision, Recall, Accuracy (weighted)
* Mask Precision / Mean IOU
* Per-class confusion matrix