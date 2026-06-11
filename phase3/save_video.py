import cv2

camera=cv2.VideoCapture(0)

frame_width=int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_Height=int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'XVID')
recorder=cv2.VideoWriter("MY video.mp4",fourcc,20,(frame_width,frame_Height))

while True:
    success,image=camera.read()
    
    if not success:
        break
    recorder.write(image)
    cv2.imshow("Recording live",image)
    
    if cv2.waitKey(1) & 0xFF==ord('q'):
        print("Quiitting...")
        break
    
camera.release()
recorder.release()
cv2.destroyAllWindows()