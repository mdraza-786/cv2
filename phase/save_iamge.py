import cv2

image= cv2.imread("D:\MY CODE\cv2\phase/raza.png")


if image is not None:
    success=cv2.imwrite("Output_raza.png",image)
    if success:
        print("Image successfuly Loaded")
    else:
        print("Failed To image is saved")
else:
    print("Error: could not load iamge ")