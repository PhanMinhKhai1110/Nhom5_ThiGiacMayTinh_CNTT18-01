import cv2
import mediapipe as mp
import math

# Khoi tao MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Mo webcam
cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)


# Tinh khoang cach giua hai diem
def distance(a, b):
    return math.sqrt(
        (a.x - b.x)**2 +
        (a.y - b.y)**2 +
        (a.z - b.z)**2
    )


# Ham dem ngon tay
def count_fingers(lm, label):

    fingers = []

    # Kiem tra ngon cai
    thumb_tip = distance(lm[4], lm[9])
    thumb_ip = distance(lm[3], lm[9])

    # Do nhay rieng cho tung ban tay
    if label == "Left":
        threshold = 1.03
    else:
        threshold = 1.15

    if thumb_tip > thumb_ip * threshold:
        fingers.append(1)
    else:
        fingers.append(0)

    # Kiem tra 4 ngon con lai
    for tip in [8, 12, 16, 20]:

        tip_distance = distance(lm[tip], lm[0])
        pip_distance = distance(lm[tip - 2], lm[0])

        if tip_distance > pip_distance * 1.1:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# Chuong trinh chinh
while True:

    success, img = cap.read()

    if not success:
        print("Khong mo duoc webcam")
        break

    # Lat anh nhu guong
    img = cv2.flip(img, 1)

    # Chuyen anh sang RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Nhan dien ban tay
    result = hands.process(rgb)

    # Khoi tao bien
    total_fingers = 0
    hand_count = 0
    left_fingers = 0
    right_fingers = 0

    if result.multi_hand_landmarks:

        hand_count = len(result.multi_hand_landmarks)

        for i, hand in enumerate(
            result.multi_hand_landmarks
        ):

            # Ve khung xuong ban tay
            mp_draw.draw_landmarks(
                img,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Lay toa do 3D cua ban tay
            if result.multi_hand_world_landmarks:
                lm = result.multi_hand_world_landmarks[i].landmark
            else:
                lm = hand.landmark

            # Phan biet tay trai va tay phai
            label = result.multi_handedness[i].classification[0].label

            # Dem ngon tay
            fingers = count_fingers(lm, label)

            count = sum(fingers)

            total_fingers += count

            # Luu so ngon cua tung tay
            if label == "Left":
                left_fingers = count
            else:
                right_fingers = count

            h, w, _ = img.shape

            # Vi tri dau 5 ngon tay
            tips = [4, 8, 12, 16, 20]

            # Danh dau tung ngon tay
            for j, tip in enumerate(tips):

                x = int(hand.landmark[tip].x * w)
                y = int(hand.landmark[tip].y * h)

                # Xanh: ngon dang gio
                # Do: ngon dang gap
                if fingers[j] == 1:
                    color = (0, 255, 0)
                else:
                    color = (0, 0, 255)

                cv2.circle(
                    img,
                    (x, y),
                    10,
                    color,
                    -1
                )

            # Hien thi so ngon tai co tay
            x = int(hand.landmark[0].x * w)
            y = int(hand.landmark[0].y * h)

            cv2.putText(
                img,
                f"{label}: {count}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

    # Nen bang thong tin
    cv2.rectangle(
        img,
        (10, 10),
        (380, 190),
        (20, 20, 20),
        -1
    )

    # So ban tay
    cv2.putText(
        img,
        f"Hands: {hand_count}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # So ngon tay trai
    cv2.putText(
        img,
        f"Left hand: {left_fingers}",
        (25, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # So ngon tay phai
    cv2.putText(
        img,
        f"Right hand: {right_fingers}",
        (25, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # Tong so ngon tay
    cv2.putText(
        img,
        f"Total fingers: {total_fingers}",
        (25, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Hien thi webcam
    cv2.imshow("Hand Gesture Recognition", img)

    # Nhan Q de thoat
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Giai phong webcam
cap.release()
hands.close()
cv2.destroyAllWindows()