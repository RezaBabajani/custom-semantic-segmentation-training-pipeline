import numpy as np
from mask2polygon import mask_to_polygon
import pycocotools


def annotation(outputs, data, image_id):
    for ind, output in enumerate(outputs['instances'].get_fields()["pred_boxes"]):
        bbox = [int(box) for box in output.to("cpu").numpy()]
        pred_classes = outputs['instances'].get_fields()["pred_classes"].to("cpu").numpy()[ind]
        masks = outputs['instances'].get_fields()["pred_masks"].to("cpu").numpy()[ind]
        # masks = masks.astype(int)
        segmentations = mask_to_polygon(masks)

        mask = np.asfortranarray(masks.astype(np.uint8))
        mask = pycocotools.mask.encode(mask)
        area = float(pycocotools.mask.area(mask))

        data["annotations"].append(
            dict(
                id=len(data["annotations"]),
                image_id=image_id,
                category_id=pred_classes,
                segmentation=segmentations,
                area=area,
                bbox=bbox,
                iscrowd=0,
            )
        )

