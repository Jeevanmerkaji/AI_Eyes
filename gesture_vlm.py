import cv2
import mediapipe as mp
import time 
from collections import deque
from vision import analyze_frame

class MotionDetector:
    def __init__(self):
        self.history =  deque()
        self.last_direction =  None
        self.last_time = 0

    def reset(self):
        self.history.clear()
        self.last_direction = None

    def update(self,hand ,gesture):

        # Only detect the movement with an open palm
        if gesture != 'Open Palm':
            self.reset()
            return None

        now = time.monotonic()

        # Get the wrist position
        x = hand[0].x
        y = hand[0].y

        self.history.append((now, x, y))

        # keep only the last 0.7 seconds
        while self.history and now - self.history[0][0] > 0.7:
            self.history.popleft()

        if len(self.history) < 3 :
            return None

        old_time, old_x , old_y =  self.history[0]

        dx = x - old_x
        dy = y - old_y

        # Ignore small or mostly vertical movements 

        if abs(dx) < 0.15 or abs(dy) > 0.12:
            return None

        # Prevent excessively frequent detection

        if now - self.last_time < 0.25:
            return None

        direction  =  "Right"  if dx > 0 else "Left"

        # Detect a reversal of direction
        if (
            self.last_direction is not None
            and direction != self.last_direction
            and now - self.last_time < 1.2
        ):
            movement =  "Wave"
            self.last_direction =  None

        else:
            movement =  f"Swipe {direction}"
            self.last_direction =  direction

        self.last_time = now
        self.history.clear()

        return movement

motion_detector =  MotionDetector()

movement_text =  ""
movement_time = 0

# Minimum seconds between two VLM calls
VLM_COOLDOWN = 10
last_vlm_time = -VLM_COOLDOWN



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

            original_frame = frame.copy()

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

                movement =  motion_detector.update(hand, gesture)

                if movement is not None:
                    print("Movemenet detected:" ,  movement)


                    movement_text = movement
                    movement_time =  time.monotonic()

                    if movement == "Wave" and time.monotonic() - last_vlm_time >= VLM_COOLDOWN:
                        # Start the cooldown before the call, so a failed call also waits
                        last_vlm_time = time.monotonic()
                        try:
                            answer =  analyze_frame(
                                original_frame,
                                "Describe what you see in the image"
                            )

                            print("AI Response:", answer)

                        except Exception as error:
                            print("VLM error:", error)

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


            if not result.hand_landmarks:
                motion_detector.reset()

            if time.monotonic() - movement_time < 1.5:
                cv2.putText(
                    frame,
                    movement_text,
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255,255, 0),
                    2
                )
            cv2.imshow("AI Eyes -  Hand tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()




