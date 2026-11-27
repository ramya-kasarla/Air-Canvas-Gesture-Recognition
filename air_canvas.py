import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam.")
    exit()

canvas = None

prev_x = 0
prev_y = 0

timestamp = 0

brush_thickness = 8

draw_color = (255, 0, 255)

eraser_mode = False

RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
PURPLE = (255, 0, 255)

toolbar_height = 100

def reset_previous_point():
    global prev_x, prev_y
    prev_x = 0
    prev_y = 0

while True:

    success, frame = cap.read()

    if not success:
        print("Could not read camera frame.")
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    cv2.rectangle(
        frame,
        (0, 0),
        (w, toolbar_height),
        (35, 35, 35),
        -1
    )

    cv2.rectangle(
        frame,
        (20, 20),
        (100, 80),
        RED,
        -1
    )

    cv2.putText(
        frame,
        "RED",
        (35, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.rectangle(
        frame,
        (120, 20),
        (200, 80),
        GREEN,
        -1
    )

    cv2.putText(
        frame,
        "GREEN",
        (125, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1
    )

    cv2.rectangle(
        frame,
        (220, 20),
        (300, 80),
        BLUE,
        -1
    )

    cv2.putText(
        frame,
        "BLUE",
        (230, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.rectangle(
        frame,
        (320, 20),
        (400, 80),
        PURPLE,
        -1
    )

    cv2.putText(
        frame,
        "PURPLE",
        (325, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.rectangle(
        frame,
        (420, 20),
        (510, 80),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        frame,
        "ERASER",
        (425, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1
    )

    cv2.rectangle(
        frame,
        (530, 20),
        (620, 80),
        (80, 80, 80),
        -1
    )

    cv2.putText(
        frame,
        "CLEAR",
        (540, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp += 1

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        index_tip = hand[8]
        index_pip = hand[6]

        middle_tip = hand[12]
        middle_pip = hand[10]

        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        mx = int(middle_tip.x * w)
        my = int(middle_tip.y * h)

        index_up = index_tip.y < index_pip.y
        middle_up = middle_tip.y < middle_pip.y

        if index_up and middle_up:

            reset_previous_point()

            cv2.putText(
                frame,
                "SELECTION MODE",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        elif index_up and not middle_up:

            cv2.putText(
                frame,
                "DRAWING MODE",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                draw_color,
                2
            )

            if y > toolbar_height:

                if prev_x == 0 and prev_y == 0:
                    prev_x = x
                    prev_y = y

                if eraser_mode:

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        (0, 0, 0),
                        brush_thickness,
                        cv2.LINE_AA
                    )

                else:

                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (x, y),
                        draw_color,
                        brush_thickness,
                        cv2.LINE_AA
                    )

                prev_x = x
                prev_y = y

            else:

                reset_previous_point()

        else:

            reset_previous_point()

        for landmark in hand:

            lx = int(landmark.x * w)
            ly = int(landmark.y * h)

            cv2.circle(
                frame,
                (lx, ly),
                3,
                (0, 255, 255),
                -1
            )

        cv2.circle(
            frame,
            (x, y),
            10,
            (255, 255, 255),
            -1
        )

        cv2.circle(
            frame,
            (mx, my),
            10,
            (0, 255, 255),
            -1
        )

    gray_canvas = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2GRAY
    )

    _, mask = cv2.threshold(
        gray_canvas,
        10,
        255,
        cv2.THRESH_BINARY
    )

    mask_inv = cv2.bitwise_not(mask)

    background = cv2.bitwise_and(
        frame,
        frame,
        mask=mask_inv
    )

    drawing = cv2.bitwise_and(
        canvas,
        canvas,
        mask=mask
    )

    output = cv2.add(
        background,
        drawing
    )

    if eraser_mode:

        cv2.putText(
            output,
            "ERASER ON",
            (w - 180, h - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    else:

        cv2.putText(
            output,
            "COLOR MODE",
            (w - 190, h - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            draw_color,
            2
        )

    cv2.putText(
        output,
        "R=Red  G=Green  B=Blue  P=Purple  E=Eraser  C=Clear",
        (20, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.imshow(
        "Air Canvas - Gesture Recognition",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):

        draw_color = RED
        brush_thickness = 8
        eraser_mode = False
        reset_previous_point()
        print("RED selected")

    elif key == ord("g"):

        draw_color = GREEN
        brush_thickness = 8
        eraser_mode = False
        reset_previous_point()
        print("GREEN selected")

    elif key == ord("b"):

        draw_color = BLUE
        brush_thickness = 8
        eraser_mode = False
        reset_previous_point()
        print("BLUE selected")

    elif key == ord("p"):

        draw_color = PURPLE
        brush_thickness = 8
        eraser_mode = False
        reset_previous_point()
        print("PURPLE selected")

    elif key == ord("e"):

        eraser_mode = True
        brush_thickness = 40
        reset_previous_point()
        print("ERASER selected")

    elif key == ord("c"):

        canvas = np.zeros_like(frame)
        reset_previous_point()
        print("Canvas cleared")

    elif key == ord("q"):

        break

cap.release()
cv2.destroyAllWindows()
detector.close()

print("Air Canvas stopped.")