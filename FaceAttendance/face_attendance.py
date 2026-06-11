import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# -------- STEP 1: Set Path for Images ----------
path = os.path.join(os.getcwd(), "ImagesAttendance")  # Absolute path
print("Looking for images in:", path)

if not os.path.exists(path):
    os.makedirs(path)
    print("✅ 'ImagesAttendance' folder created. Add student images inside it and rerun the program.")
    exit()

images = []
classNames = []
myList = os.listdir(path)

if len(myList) == 0:
    print("⚠️ No images found in 'ImagesAttendance'. Please add some student images.")
    exit()

print("Total Students Found:", myList)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is None:
        print(f"⚠️ Could not read {cl}, skipping...")
        continue
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])  # filename = student name
print("Class Names:", classNames)


# -------- STEP 2: Encode known faces ----------
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # ✅ Convert to RGB
        try:
            encode = face_recognition.face_encodings(img)[0]
            encodeList.append(encode)
        except:
            print("⚠️ Face not found in image. Skipping...")
    return encodeList


encodeListKnown = findEncodings(images)
print("✅ Encoding Complete")


# -------- STEP 3: Mark Attendance ----------
def markAttendance(name):
    folder_path = os.path.dirname(os.path.abspath(__file__))   # Script folder
    file_path = os.path.join(folder_path, "Attendance.csv")    # CSV yahin banega

    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write("Name,Date,Time\n")  # ✅ Added newline

    with open(file_path, "r+") as f:
        myDataList = f.readlines()
        nameList = [line.split(",")[0] for line in myDataList]
        if name not in nameList:   # Avoid duplicate entry
            now = datetime.now()
            dtString = now.strftime("%H:%M:%S")
            dateToday = now.strftime("%d-%m-%Y")
            f.write(f"\n{name},{dateToday},{dtString}")
            f.flush()


# -------- STEP 4: Start Webcam ----------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        print("❌ Camera not found!")
        break

    # Resize for fast processing
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)   # ✅ Corrected (RGB not Gray)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(
                img, name, (x1 + 6, y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
            )
            markAttendance(name)

    cv2.imshow("Webcam", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # Press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()
