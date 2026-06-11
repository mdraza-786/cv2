import cv2

image= cv2.imread("D:\MY CODE\cv2\phase/raza.png")
if image is not None:
    h,w,c=image.shape

    print(f"Image Loaded:\n Height: {h}\nWidth: {w}\nchannels: {c}")
    
else:
    print("Could not Load image ")
