import cv2
 
image=cv2.imread("phase2/raza.png")

if image is None:
    print("Could: not loaded image")
    
else:
    (h,w)=image.shape[:2]
    center = w//2,h//2
    resized=cv2.resize(image,(300,300))
    
    M= cv2.getRotationMatrix2D(center,90,1.0)
    rotated=cv2.warpAffine(resized,M,(w,h))
    cv2.imshow("Orignal Image",image)
    cv2.imshow("Rotated Image ",rotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    