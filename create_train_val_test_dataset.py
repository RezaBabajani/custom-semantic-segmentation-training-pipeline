import shutil
from sklearn.model_selection import train_test_split
from utils import *
from detectron2.data import detection_utils as utils
import detectron2.data.transforms as T
import copy
import cv2
import base64

path_to_image = "./datasets/total/images/"
path_to_labels = "./datasets/total/labels/"

classes = ["B bumper", "B glass", "BL door", "BL light", "BR door", "BR light",
           "F bumper", "F glass", "FL door", "FL light", "FR door", "FR light", "Hood",
           "L mirror", "R mirror", "Tailgate", "Wheel", "BL wing", "FL wing", "BR window"
    , "FR window", "BL window", "FL window", "BR wing", "FR wing", "R sills", "L sills"]


def move_file_to_folder(list_of_files, destination_folder):
    for f in list_of_files:
        try:
            shutil.copy(f, destination_folder)
        except:
            print(f)
            assert False


img = []
labels = []

for file in os.listdir(path_to_image):
    if file.endswith("jpg"):
        name = os.path.splitext(os.path.basename(file))
        img.append(path_to_image + file)
        labels.append(path_to_labels + name[0] + '.json')

train_image, val_image, train_annotation, val_annotation = train_test_split(img, labels, test_size=0.1, random_state=1)

train_image, test_image, train_annotation, test_annotation = train_test_split(train_image, train_annotation,
                                                                              test_size=0.11, random_state=1)


def remove_files(path):
    filelist = [f for f in os.listdir(path)]
    for f in filelist:
        os.remove(os.path.join(path, f))


# Path for saving images
train_path = "./datasets/total/train"
val_path = "./datasets/total/val"
test_path = "./datasets/total/test"

# Delete the existing files in the directories
remove_files(train_path)
remove_files(val_path)
remove_files(test_path)

# Move image files to the directory
move_file_to_folder(train_image, train_path)
move_file_to_folder(val_image, val_path)
move_file_to_folder(test_image, test_path)

move_file_to_folder(train_annotation, train_path)
move_file_to_folder(val_annotation, val_path)
move_file_to_folder(test_annotation, test_path)

# Apply data augmentation
dataset_dicts_train = get_data_dicts(train_path, classes)
dataset_dicts_val = get_data_dicts(val_path, classes)
dataset_dicts_test = get_data_dicts(test_path, classes)


def image_to_base64(image):
    encoded_string = base64.b64encode(image)
    return encoded_string.decode('utf-8')


def augmentation(dataset_dict1):
    dataset_dict = copy.deepcopy(dataset_dict1)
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
    # dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).astype("float32"))

    annos = [
        utils.transform_instance_annotations(obj, transforms, image.shape[:2])
        for obj in dataset_dict.pop("annotations")
    ]

    # Create a labelme format annotation dictionary for each object
    annotations = []
    for anno in annos:
        if anno['segmentation'] and len(anno['segmentation'][0]) > 5:
            px = []
            py = []
            for i in range(0, len(anno['segmentation'][0])):
                if i % 2:
                    py.append(anno['segmentation'][0][i])  # x coord
                else:
                    px.append(anno['segmentation'][0][i])  # y-coord
            # px = [anno['segmentation'][0][i] for i in range(0, len(anno['segmentation'][0])) if i % 2]  # x coord
            # py = [a[1] for a in anno['segmentation']]  # y-coord
            poly = [[x, y] for x, y in zip(px, py)]  # poly for segmentation
            # poly = [p for x in poly for p in x]

            annotation = {
                "label": classes[anno['category_id']],
                "points": poly,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {}
            }
            annotations.append(annotation)

    file_name = os.path.basename(os.path.normpath(os.path.basename(os.path.normpath(dataset_dict["file_name"]))))

    # Encode the image as a base64 string
    retval, buffer = cv2.imencode('.png', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # Create a labelme format dictionary for the image
    labelme_data = {"version": "4.5.6", "flags": {}, "imagePath": file_name,
                    "imageData": img_base64,
                    "shapes": annotations, "imageHeight": dataset_dict['height'], "imageWidth": dataset_dict['width']}
    # instances = utils.annotations_to_instances(annos, image.shape[:2])
    # dataset_dict["instances"] = utils.filter_empty_instances(instances)
    return labelme_data, image


for i in range(0, 10):
    for input_val in dataset_dicts_val:
        dataset_dicts_aug_val, img_aug_val = augmentation(input_val)

        cv2.imwrite("." + input_val["file_name"].split(".")[1] + "_" + "aug_" + str(i + 1) + ".jpg", img_aug_val)
        # Serializing json
        json_object = json.dumps(dataset_dicts_aug_val, indent=4, default=str)
        # Writing to sample.json
        with open("." + input_val["file_name"].split(".")[1] + "_" + "aug_" + str(i + 1) + ".json", "w") as outfile:
            outfile.write(json_object)

    for input_test in dataset_dicts_test:
        dataset_dicts_aug_test, img_aug_test = augmentation(input_test)

        cv2.imwrite("." + input_test["file_name"].split(".")[1] + "_" + "aug_" + str(i + 1) + ".jpg", img_aug_test)
        # Serializing json
        json_object = json.dumps(dataset_dicts_aug_test, indent=4, default=str)
        # Writing to sample.json
        with open("." + input_test["file_name"].split(".")[1] + "_" + "aug_" + str(i + 1) + ".json", "w") as outfile:
            outfile.write(json_object)
