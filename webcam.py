import cv2

cap =  cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to access Webcam")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("AI Eyes", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.releas()

cv2.destroyAllWindows()



