import cv2
import numpy as np
# ---- Record Video ----
def record_video():
    cap=cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera is Not Open")
        return
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    recorder=cv2.VideoWriter("raza.avi",fourcc,20.0,(width,height))
    print("Recording...(q= stop,p = pause)")
    paused = False
    
    while True:
        if not paused:
            ret,frame = cap.read()
            if not ret:
                break
            recorder.write(frame)
            cv2.imshow("Recording",frame)
        else:
            cv2.imshow("Recording[PAUSED]",frame)
        key=cv2.waitKey(1) & 0xFF 
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
    
    cap.release()
    recorder.release()
    cv2.destroyAllWindows()
    print("Video Saved as output.avi")
    
# ---- Play Video ----
def play_videoo():
    cap= cv2.VideoCapture("raza.avi")
    if  not cap.isOpened():
        print("Camera is not Opend")
        return
    print("playiing...(q=quit p=pause)")
    paused=False
    while True:
        if not paused:
            ret,frame=cap.read()
            if not ret:
                break
            cv2.imshow("Playback",frame)
        else:
            cv2.imshow("playback [PAUSED]",frame)
            
        key=cv2.waitKey(25) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()
def menu():
    while True:
        img = np.ones((400, 600, 3), dtype="uint8") * np.array([214,183,48], dtype="uint8")
        cv2.putText(img,"1_Record Video",(50,100),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),3)
        cv2.putText(img,"2_Play Video",(50,170),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),3)
        cv2.putText(img,"3_Exit",(50,240),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),3)
        
        cv2.imshow("Menu(press1/2/3)",img)
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        if key == ord('1'):
         record_video()
        elif key == ord('2'):
            play_videoo()
        elif key == ord('3'):
            print("Bye!")
            break
        
if __name__ == "__main__":
    menu()
        