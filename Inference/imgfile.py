import os.path as osp
import cv2
import os
from detectron2.utils.visualizer import ColorMode, Visualizer
from mask_info import annotation


def images(test_folder, output_dir, data, out_ann_file, predictor):
    for image_id, file_name in enumerate(os.listdir(test_folder)):
        if file_name.endswith("jpg") or file_name.endswith("png"):
            print("Generating dataset from:", file_name)

            img = cv2.imread(test_folder + file_name)
            out_img_file = osp.join(output_dir, "JPEGImages", file_name)
            cv2.imwrite(out_img_file, img)
            img_height = img.shape[0]
            img_width = img.shape[1]

            data["images"].append(
                dict(
                    license=0,
                    url=None,
                    file_name=osp.relpath(out_img_file, osp.dirname(out_ann_file)),
                    height=img_height,
                    width=img_width,
                    date_captured=None,
                    id=image_id,
                )
            )

            outputs = predictor(img)

            annotation(outputs, data, image_id)
            # v = Visualizer(img[:, :, ::-1],
            #                metadata={},
            #                scale=0.8,
            #                instance_mode=ColorMode.SEGMENTATION  # removes the colors of unsegmented pixels
            #                )
            # v = v.draw_instance_predictions(outputs["instances"].to("cpu"))
            # detected_img = cv2.cvtColor(v.get_image()[:, :, ::-1], cv2.COLOR_BGR2RGB)
            # out_detected_img_file = osp.join(output_dir, "Visualization", file_name)
            # cv2.imwrite(out_detected_img_file, detected_img)
        else:
            continue
