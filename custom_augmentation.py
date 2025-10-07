from detectron2.data import detection_utils as utils
import detectron2.data.transforms as T
import copy
import torch
from detectron2.engine import DefaultTrainer
from detectron2.data import build_detection_train_loader, DatasetCatalog, MetadataCatalog
import numpy as np
import pandas as pd
import re
import os

from detectron2.evaluation.evaluator import DatasetEvaluator
import pycocotools.mask as mask_util
from detectron2.structures import polygons_to_bitmask


def enc_targs(targ, width, height):
    encoded = []
    targ_masks_class = [polygons_to_bitmask(np.asarray(poly), height, width) for poly in targ]
    encoded.extend(
        [mask_util.encode(np.asarray(t, order="F")) for t in targ_masks_class])
    return encoded


def conf_matrix_calc(pred, targ, width, height, classes, iou_thresh):
    # Create a dictionary for saving iou
    save_iou = {}
    for i, c in enumerate(classes):
        save_iou[c] = []

    # Initialize an empty confusion matrix
    confusion_matrix = np.zeros(((len(classes) + 1), (len(classes)) + 1), dtype=np.int64)

    # True classes
    labels = [targ[i]["category_id"] for i in range(len(targ))]

    # Predicted masks
    pred_masks = [pred['instances'].pred_masks.cpu().numpy()[i] for i in range(len(pred['instances']))]
    # Predicted classes
    pred_classes = [pred['instances'].pred_classes.cpu().numpy()[i] for i in range(len(pred['instances']))]

    labels_detected = np.zeros(len(labels))
    detections_matched = np.zeros(len(pred_classes))

    # Loop over the classes
    for class_idx, true_class in enumerate(labels):
        targ_masks_class = [targ[i]["segmentation"] for i in range(len(targ)) if targ[i]["category_id"] == true_class]
        enc_targs_class = enc_targs(targ_masks_class, width, height)

        max_iou = iou_thresh
        d_class_max_iou = None
        d_idx_max_iou = None
        for idx, id_class in enumerate(pred_classes):
            enc_preds_class = [mask_util.encode(np.asarray(pred_masks[idx], order='F'))]
            ious_class = mask_util.iou(enc_preds_class, enc_targs_class, [0] * len(enc_targs_class))

            # Update the confusion matrix for the current class
            ious_max = max(ious_class)[0]
            if ious_max >= max_iou:
                max_iou = ious_max
                d_class_max_iou = id_class
                d_id_max_iou = idx

        if d_class_max_iou is not None:
            confusion_matrix[true_class, d_class_max_iou] += 1
            labels_detected[class_idx] = 1
            detections_matched[d_id_max_iou] = 1
            if true_class == d_class_max_iou:
                save_iou[classes[true_class]].append(max_iou)

    for i in np.where(labels_detected == 0)[0]:
        confusion_matrix[labels[i], -1] += 1

    for i in np.where(detections_matched == 0)[0]:
        confusion_matrix[-1, pred_classes[i]] += 1

    return confusion_matrix, save_iou


class MAPIOUEvaluator(DatasetEvaluator):
    def __init__(self, cfg, dataset_name):
        self.weighted_iou = None
        self.weighted_accuracy = None
        self.weighted_recall = None
        self.weighted_precision = None
        self.precision = None
        self.accuracy = None
        self.recall = None
        self.mask_precision = None
        self.cfg = cfg

        # Class weights according to their importance
        self.class_weight = {
            "B bumper": 1, "B glass": 0.5, "BL door": 1, "BL light": 0.6, "BR door": 1, "BR light": 0.6, "F bumper": 1,
            "F glass": 0.5, "FL door": 1, "FL light": 0.6, "FR door": 1, "FR light": 0.6, "Hood": 0.8, "L mirror": 0.6,
            "R mirror": 0.6, "Tailgate": 0.8, "Wheel": 0.5, "BL wing": 1, "FL wing": 1, "BR window": 0.6, "FR window": 0.6,
            "BL window": 0.6, "FL window": 0.6, "BR wing": 1, "FR wing": 1, "R sills": 1, "L sills": 1, "null": 1
        }

        # Take the val_dataset
        dataset_dicts = DatasetCatalog.get(dataset_name)
        microcontroller_metadata = MetadataCatalog.get(dataset_name)

        # Take class names
        self.classes = microcontroller_metadata.get("thing_classes", None)

        # Create an empty numpy array for confusion matrix (extra column and row related to null)
        self.conf_matrix = np.zeros(((len(self.classes) + 1), (len(self.classes)) + 1), dtype=np.int64)
        self.confusion_indexes = microcontroller_metadata.get("thing_classes") + ["null"]

        # Create a dictionary for saving iou
        self.iou = {}
        for i, c in enumerate(self.classes):
            self.iou[c] = []

        self.annotations_cache = {item['image_id']: item['annotations'] for item in dataset_dicts}

    def reset(self):
        self.accuracy = []
        self.precision = []
        self.recall = []

    def process(self, inputs, outputs):
        for inp, out in zip(inputs, outputs):
            # if len(out['instances']) == 0:
            #     self.accuracy.append(0)
            # else:
            targ = self.annotations_cache[inp['image_id']]
            width = inp["width"]
            height = inp["height"]

            confusion_matrix, iou = conf_matrix_calc(out, targ, width, height, self.classes, iou_thresh=0.7)

            self.conf_matrix += confusion_matrix
            for k, v in iou.items():
                if len(v) > 0:
                    mean_value = np.mean(v)
                    self.iou[k].append(mean_value)
                elif len(v) == 0:
                    self.iou[k].append(0)

    def evaluate(self):
        # Confusion matrix dataframe
        df_confusion_matrix = pd.DataFrame(self.conf_matrix.astype(int), columns=self.confusion_indexes,
                                           index=self.confusion_indexes)

        # Calculate precision, recall, and accuracy for each class
        TP = []
        FP = []
        FN = []

        for class_name in self.classes:
            true_pos = df_confusion_matrix.loc[class_name, class_name]
            false_pos = df_confusion_matrix[class_name].sum() - true_pos
            false_neg = df_confusion_matrix.loc[class_name].sum() - true_pos

            if (true_pos + false_pos) == 0:
                precision = 0
            else:
                precision = true_pos / (true_pos + false_pos)

            if (true_pos + false_neg) == 0:
                recall = 0
            else:
                recall = true_pos / (true_pos + false_neg)

            if df_confusion_matrix.values.sum() == 0:
                accuracy = 0
            else:
                accuracy = true_pos / df_confusion_matrix.values.sum()

            TP.append(true_pos)
            FP.append(false_pos)
            FN.append(false_neg)

            self.precision.append(precision)
            self.recall.append(recall)
            self.accuracy.append(accuracy)

        # IOU of each car parts daraframe
        weighted_sum = 0
        total_weight = 0
        for c in self.classes:
            if c in self.iou:
                iou_value = np.mean(self.iou[c])  # Get the single IOU value for the class
                weight = self.class_weight[c]  # Get the weight for the class
                weighted_sum += iou_value * weight
                total_weight += weight

        if total_weight > 0:
            self.weighted_iou = weighted_sum / total_weight
        else:
            self.weighted_iou = 0

        # Compute weighted precision, recall, and accuracy
        self.weighted_precision = sum(
            self.precision * np.array([self.class_weight[c] for c in self.classes])) / total_weight
        self.weighted_recall = sum(self.recall * np.array([self.class_weight[c] for c in self.classes])) / total_weight
        self.weighted_accuracy = sum(
            self.accuracy * np.array([self.class_weight[c] for c in self.classes])) / total_weight

        # Create a DataFrame to store the results of precision, accuracy, recall for each class
        res = pd.DataFrame({
            'True Positive': TP,
            'False Negative': FN,
            'False Positive': FP,
            'Class Weight': [self.class_weight[c] for c in self.classes],
            'Precision': self.precision * np.array([self.class_weight[c] for c in self.classes]),
            'Recall': self.recall * np.array([self.class_weight[c] for c in self.classes]),
            'Accuracy': self.accuracy * np.array([self.class_weight[c] for c in self.classes]),
            "IOU": [np.mean(self.iou[c]) for c in self.classes]
        }, index=self.classes)

        id_ter = []
        # Save dataframes into the output
        for filename in os.listdir(self.cfg.OUTPUT_DIR):
            if filename.startswith("results") and filename.endswith(".csv"):
                match = re.search(r'\d+', filename)

                if match:
                    id_ter.append(int(match.group()))
                else:
                    print("No number found in filename")

        iteration = max(id_ter, default=0) + self.cfg.TEST.EVAL_PERIOD

        res.to_csv(os.path.join(self.cfg.OUTPUT_DIR, f"results_{iteration}.csv"), sep=';')
        df_confusion_matrix.to_csv(os.path.join(self.cfg.OUTPUT_DIR, f"confusion_matrix_{iteration}.csv"), sep=';')

        return {"Accuracy": np.mean(self.weighted_accuracy), "Precision": np.mean(self.weighted_precision),
                "Recall": np.mean(self.weighted_recall), "Mask Precision": np.mean(self.weighted_iou)}


def custom_mapper(dataset_dict):
    dataset_dict = copy.deepcopy(dataset_dict)
    image = utils.read_image(dataset_dict["file_name"], format="BGR")
    transform_list = [
        T.RandomBrightness(0.9, 1.1),
        T.RandomContrast(0.9, 1.1),
        T.RandomSaturation(0.9, 1.1),
        T.RandomApply(
            T.RandomRotation(angle=[-10, 10], expand=True, center=None, sample_style="range", interp=None),
            prob=0.50),
        T.RandomCrop(crop_type="relative_range", crop_size=(0.4, 0.4))
    ]

    image, transforms = T.apply_transform_gens(transform_list, image)
    dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).astype("float32"))

    annos = [
        utils.transform_instance_annotations(obj, transforms, image.shape[:2])
        for obj in dataset_dict.pop("annotations")
        if obj.get("iscrowd", 0) == 0
    ]
    instances = utils.annotations_to_instances(annos, image.shape[:2])
    dataset_dict["instances"] = utils.filter_empty_instances(instances)
    return dataset_dict


class AugTrainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=custom_mapper)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return MAPIOUEvaluator(cfg, dataset_name)
