import cv2
import mediapipe as mp
import time 

def detect_fingers(hand):

    fingers = []

    fingerstio_ids = [8, 12, 16 ,20]

    for tip in fingerstio_ids:

        if hand[tip].y < hand[tip -2].y:
            fingers.append(1)


        else:
            fingers.append(0)

    return fingers


def recognize_gesture(fingers):

    if fingers == [1, 1, 1, 1]:
        return "Open Palm"

    elif fingers == [0, 0, 0, 0]:
        return "Closed Fist"

    elif fingers == [1, 0, 0, 0]:
        return "Pointing Finger"

    elif fingers == [1, 1, 0, 0]:
        return "Victory"

    else:
        return "Unknown Gesture"

        
options =  mp.tasks.vision.HandLandmarkerOptions(
    base_options = mp.tasks.BaseOptions(
        model_asset_path = "models/hand_landmarker.task"
    ),

    running_mode =  mp.tasks.vision.RunningMode.VIDEO,
    num_hands = 1
)


# open webcam

cap=  cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to access Webcam")

try:

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:

        while True:
            ret, frame  =  cap.read()

            if not ret:
                break


            # Mirror the camera image 
            frame =  cv2.flip(frame,1)

            # convert the BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Prepare image for MediaPipe
            mp_image = mp.Image(
                image_format=  mp.ImageFormat.SRGB,
                data = rgb_frame

            )

            # detect the landHandmarks

            timestamp =  time.monotonic_ns() // 1_000_000

            result =  detector.detect_for_video(
                mp_image, timestamp
            )

            height, width, _ = frame.shape


            #Draw the detected landmarks

            for hand in result.hand_landmarks:

                fingers = detect_fingers(hand)
                gesture = recognize_gesture(fingers)

                cv2.putText(
                    frame,
                    gesture,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                for index, landmark in enumerate(hand):


                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(frame, (x,y), 5 , (0,255,0), -1)


                    cv2.putText(
                        frame, str(index), (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1

                    )

            cv2.imshow("AI Eyes -  Hand tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()




