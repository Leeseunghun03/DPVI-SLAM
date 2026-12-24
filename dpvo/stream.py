import os
from itertools import chain
from pathlib import Path

import cv2
import numpy as np


def erp_intrinsics(ht, wd):
    """ pixels per radian and image center of a full equirectangular image """
    return np.array([wd / (2 * np.pi), ht / np.pi, wd / 2, ht / 2])


def resize_erp(image, scale=1.0):
    """ resize to multiples of 16, cropping would break the 360 x 180 field of view """
    h, w, _ = image.shape
    size = (round(w * scale / 16) * 16, round(h * scale / 16) * 16)
    if size == (w, h):
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def image_stream(queue, imagedir, stride, skip=0, tstamps=None):
    """ image generator """
    assert os.path.exists(imagedir), imagedir

    img_exts = ["*.png", "*.jpeg", "*.jpg"]
    image_list = sorted(chain.from_iterable(Path(imagedir).glob(e) for e in img_exts))
    if tstamps is None:
        tstamps = range(len(image_list))
    assert len(tstamps) == len(image_list), "one timestamp per image is required"

    for t, imfile in list(zip(tstamps, image_list))[skip::stride]:
        image = resize_erp(cv2.imread(str(imfile)))
        queue.put((t, image, erp_intrinsics(*image.shape[:2])))

    queue.put((-1, None, None))


def video_stream(queue, videofile, stride, skip=0):
    """ video generator """
    assert os.path.exists(videofile), videofile
    cap = cv2.VideoCapture(videofile)

    t = 0

    for _ in range(skip):
        ret, image = cap.read()

    while True:
        # Capture frame-by-frame
        for _ in range(stride):
            ret, image = cap.read()
            # if frame is read correctly ret is True
            if not ret:
                break

        if not ret:
            break

        image = resize_erp(image, scale=0.5)
        queue.put((t, image, erp_intrinsics(*image.shape[:2])))

        t += 1

    queue.put((-1, None, None))
    cap.release()
