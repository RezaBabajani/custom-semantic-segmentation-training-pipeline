import numpy as np
import cv2
import math


# This code will convert the binary mask which is predicted by detectron 2 into
# polygon points

def dist(p, q):
    "Return the Euclidean distance between points p and q."
    return math.hypot(p[0] - q[0], p[1] - q[1])


def remove_point(input_list, threshold=7):
    "Remove points that they're distance is less than 7 pixel"
    points = input_list.copy()
    for idx, x in enumerate(points):
        for idy, y in enumerate(input_list):
            if idy > idx:
                if dist(x, y) < threshold and y in points:
                    points.remove(y)
            else:
                continue
    return points


def mask_to_polygon(mask):
    # cv2.RETR_CCOMP flag retrieves all the contours and arranges them to a 2-level
    # hierarchy. External contours (boundary) of the object are placed in hierarchy-1.
    # Internal contours (holes) are placed in hierarchy-2.
    # cv2.CHAIN_APPROX_NONE flag gets vertices of polygons from contours.
    mask = np.ascontiguousarray(mask)  # some versions of cv2 does not support incontiguous arr
    res = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hierarchy = res[-1]
    if hierarchy is None:  # empty mask
        return []
    res = res[-2]

    points = [x.tolist() for x in res[0]]
    points = [element for innerList in points for element in innerList]
    cord = remove_point(points)

    res = [np.array([x for sublist in cord for x in sublist])]

    # res = [x.flatten() for x in res]
    # These coordinates from OpenCV are integers in range [0, W-1 or H-1].
    # We add 0.5 to turn them into real-value coordinate space. A better solution
    # would be to first +0.5 and then dilate the returned polygon by 0.5.
    res = [x + 0.5 for x in res if len(x) >= 6]
    return res
