import cv2
from pathlib import Path
import os


img_folder = Path("Inference/carizy")
imgsize = 640
save_path = "./croped_imgs/"

for i, file in enumerate(img_folder.glob("*.jpg")):
    file = str(file)
    file_name = file.split("/")[-1]

    img = cv2.imread(file_name)
    old_size = img.shape[:2]

    # Resize image by keeping the aspect ratio
    ratio = float(imgsize) / max(old_size)
    new_size = tuple([int(x * ratio) for x in old_size])

    resized = cv2.resize(img, (new_size[1], new_size[0]))

    # Calculate the difference between desired img size and real one
    # in order to add the padding

    delta_w = imgsize - new_size[1]
    delta_h = imgsize - new_size[0]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    color = [0, 0, 0]
    new_im = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                value=color)

    print(img.shape[:2], " --> ", new_im.shape[:2])

    cv2.imwrite(os.path.join(save_path + str(i) + '.jpg'), new_im)
    print(save_path + str(i) + '.jpg', "has been save successfully")