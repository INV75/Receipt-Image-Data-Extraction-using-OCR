import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.filters import threshold_local
from PIL import Image

img = Image.open(r'C:\Users\Lenovo\Pictures\DIP_Project\DM.jpeg')
img.thumbnail((800, 800), Image.Resampling.LANCZOS)

import matplotlib.pyplot as plt
from PIL import Image

# Open the image
img = Image.open(r'C:\Users\Lenovo\Pictures\DIP_Project\DM.jpeg')
plt.axis('off')  # Hide axes
plt.imshow(img)
plt.show()


def opencv_resize(image, ratio):
    width = int(image.shape[1] * ratio)
    height = int(image.shape[0] * ratio)
    dim = (width, height)
    return cv2.resize(image, dim, interpolation = cv2.INTER_AREA)

def plot_rgb(image):
    plt.figure(figsize=(16,10))
    return plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))



def plot_gray(image):
    plt.figure(figsize=(16,10))
    return plt.imshow(image, cmap='Greys_r')



image = cv2.imread(r'C:\Users\Lenovo\Pictures\DIP_Project\DM.jpeg')
# Downscale image as finding receipt contour is more efficient on a small image
resize_ratio = 500 / image.shape[0]
original = image.copy()
image = opencv_resize(image, resize_ratio)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plot_gray(gray)



# Display the image using matplotlib
#plt.imshow(gray)
#plt.axis('off')  # Hide axes
#plt.show()

blurred = cv2.GaussianBlur(gray, (5, 5), 0)
plot_gray(blurred)

plt.imshow(blurred)
plt.show()

rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
dilated = cv2.dilate(blurred, rectKernel)
plot_gray(dilated)

plt.imshow(dilated)
plt.show()

edged = cv2.Canny(dilated, 100, 200, apertureSize=3)
plot_gray(edged)

plt.imshow(edged)
plt.show()

contours, hierarchy = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
image_with_contours = cv2.drawContours(image.copy(), contours, -1, (0,255,0), 3)
plot_rgb(image_with_contours)

plt.imshow(image_with_contours)
plt.show()

largest_contours = sorted(contours, key = cv2.contourArea, reverse = True)[:10]
image_with_largest_contours = cv2.drawContours(image.copy(), largest_contours, -1, (0,255,0), 3)
plot_rgb(image_with_largest_contours)

plt.imshow(image_with_largest_contours)
plt.show()

def approximate_contour(contour):
    peri = cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, 0.032 * peri, True)

def get_receipt_contour(contours):    

    for c in contours:
        approx = approximate_contour(c)
      
        if len(approx) == 4:
            return approx
        
        get_receipt_contour(largest_contours)



#receipt_contour = get_receipt_contour(largest_contours)
#image_with_receipt_contour = cv2.drawContours(image.copy(), [receipt_contour], -1, (0, 255, 0), 2)
#plot_rgb(image_with_receipt_contour)

