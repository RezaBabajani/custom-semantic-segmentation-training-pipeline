from detectron2.data.datasets import register_coco_instances
from utils import *


def register_dataset(dataset_path, train_dataset_name, val_dataset_name, dataset_type, classes):
    """ Define your dataset type (either coco_instance or labelme) --> Tha major difference between two types of datasets
        is that in coco_instance you will have only one .json file wih all the information of all images whereas in labelme format
        you have one .json file for each image """

    ####################################
    ######## Register dataset  #########
    ####################################

    if dataset_type == "coco_instance":
        train_annotation_path = "./datasets/train.json"
        val_annotation_path = "./datasets/val.json"
        img_path = "./datasets/"
        register_coco_instances(name=train_dataset_name, metadata={}, json_file=train_annotation_path,
                                image_root=img_path)

        register_coco_instances(name=val_dataset_name, metadata={}, json_file=val_annotation_path,
                                image_root=img_path)

        microcontroller_metadata = MetadataCatalog.get(train_dataset_name)
        dataset_dicts = DatasetCatalog.get(train_dataset_name)
        val_dataset = DatasetCatalog.get(val_dataset_name)

    elif dataset_type == "labelme":
        for d in [train_dataset_name, val_dataset_name]:
            DatasetCatalog.register(
                d,
                lambda d=d: get_data_dicts(dataset_path + d, classes)
            )
            MetadataCatalog.get(d).set(thing_classes=classes)

        microcontroller_metadata = MetadataCatalog.get("train")
        dataset_dicts = get_data_dicts(dataset_path + d, classes)
        val_dataset = get_data_dicts(dataset_path + val_dataset_name, classes)
    # elif dataset_type == "labelme_panoptic":
    #     for d in [train_dataset_name, val_dataset_name]:
    #         DatasetCatalog.register(
    #              d,
    #             lambda d=d: get_data_dicts_panoptic(dataset_path+d, classes, img_path+d)
    #         )
    #         MetadataCatalog.get(d).set(thing_classes=classes)
    #
    #     microcontroller_metadata = MetadataCatalog.get("train")
    #     dataset_dicts = get_data_dicts_panoptic(dataset_path+d, classes, img_path+d)
    else:
        raise TypeError("Please select correct dataset type (coco_instance or labelme)")

    return dataset_dicts, val_dataset, microcontroller_metadata
