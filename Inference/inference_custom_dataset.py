from coco2labelme import CocoDatasetHandler
import os
import json
import os.path as osp
import datetime
import numpy as np

from labels import categories
from imgfile import images
from model import model_cfg


np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
###########################################################
########## Creating directory for saving results ##########
###########################################################

output_dir = "./results"
if osp.exists(output_dir):
    print("Output directory already exists:", output_dir)

else:
    os.makedirs(output_dir)
    os.makedirs(osp.join(output_dir, "JPEGImages"))
    os.makedirs(osp.join(output_dir, "Visualization"))
    print("Creating dataset:", output_dir)

out_ann_file = osp.join(output_dir, "annotations.json")

now = datetime.datetime.now()


# Encoder for converting numpy data into json dict format
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


# Information for coco annotation format
data = dict(
    info=dict(
        description=None,
        url=None,
        version=None,
        year=now.year,
        contributor=None,
        date_created=now.strftime("%Y-%m-%d %H:%M:%S.%f"),
    ),
    licenses=[
        dict(
            url=None,
            id=0,
            name=None,
        )
    ],
    images=[
        # license, url, file_name, height, width, date_captured, id
    ],
    type="instances",
    annotations=[
        # segmentation, area, iscrowd, image_id, bbox, category_id, id
    ],
    categories=[
        # supercategory, id, name
    ],
)


######### Model ##########
predictor = model_cfg()
##########################

# test_folder = Path("../croped_imgs")
test_folder = "./carizy/"


###########################################################
######################## Main loop ########################
###########################################################

# Add labels into data category #
categories(data)
#################################

# Add images information into data images #
images(test_folder, output_dir, data, out_ann_file, predictor)
###########################################

# Save data into json file with coco format #
#############################################
with open(out_ann_file, "w") as f:
    json.dump(data, f, cls=NpEncoder)


###########################################################
###################### coco2labelme #######################
###########################################################
ds = CocoDatasetHandler(out_ann_file, test_folder)
ds.coco2labelme()
ds.save_labelme(ds.labelme.keys(), './labelme/')
