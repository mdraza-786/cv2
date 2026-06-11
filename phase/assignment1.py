import cv2

image_locatin=input("Enter Image Location: ")
image=cv2.imread(image_locatin)

gray_scale=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

print("1.Show\n2.Save")
op=input("Enter Your Option: ")

if op=="1":
    cv2.imshow("Grayscale Image",gray_scale)
    cv2.waitKey()
    cv2.destroyAllWindows()
elif op=="2":
    save_location=input("Enter Your save image location: R")
    cv2.imwrite(save_location,image)
else:
    print("wrong input")
    
