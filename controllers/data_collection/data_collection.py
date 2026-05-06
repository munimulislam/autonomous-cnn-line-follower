import os
import numpy as np
import cv2
from controller import Robot, Keyboard

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data")
LABELS = ["left", "straight", "right"]
SPEED = 5.0
TURN_SPEED = 2.0
SAVE_EVERY = 2
TARGET = 600
IMG_W = 320
IMG_H = 320

for label in LABELS:
    os.makedirs(os.path.join(BASE_DIR, label), exist_ok=True)

robot = Robot()
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)

wheel1 = robot.getDevice("wheel1")
wheel2 = robot.getDevice("wheel2")
wheel3 = robot.getDevice("wheel3")
wheel4 = robot.getDevice("wheel4")

for m in [wheel1, wheel2, wheel3, wheel4]:
    m.setPosition(float("inf"))
    m.setVelocity(0.0)

keyboard = robot.getKeyboard()
keyboard.enable(timestep)


def set_speed(left_v, right_v):
    wheel1.setVelocity(left_v)
    wheel3.setVelocity(left_v)
    wheel2.setVelocity(right_v)
    wheel4.setVelocity(right_v)


def get_frame():
    raw = camera.getImageArray()
    img = np.array(raw, dtype=np.uint8)

    return img


saved = {"left": 0, "straight": 0, "right": 0}
warned = False
frame_idx = 0

print(f"Saving to: {BASE_DIR}")
print("Controls: ")
print("UP=straight  LEFT=left  RIGHT=right  DOWN=brake")
print("S=stats  Q=quit")

running = True

while robot.step(timestep) != -1 and running:
    key = keyboard.getKey()
    label = None

    if key == Keyboard.UP:
        set_speed(SPEED, SPEED)
        label = "straight"

    elif key == Keyboard.LEFT:
        set_speed(-TURN_SPEED, SPEED)
        label = "left"

    elif key == Keyboard.RIGHT:
        set_speed(SPEED, -TURN_SPEED)
        label = "right"

    elif key == Keyboard.DOWN:
        set_speed(0.0, 0.0)

    elif key == ord("S"):
        print(f"  → {saved}  total: {sum(saved.values())}")

    elif key == ord("Q"):
        print("\n Stopping")
        running = False

    else:
        set_speed(0.0, 0.0)

    if label is not None and (frame_idx % SAVE_EVERY == 0):
        frame = get_frame()
        idx = saved[label]
        path = os.path.join(BASE_DIR, label, f"frame_{idx:05d}.jpg")
        cv2.imwrite(path, frame)
        saved[label] += 1

        total = sum(saved.values())

        if total % 100 == 0:
            print(f"Saved: {saved}  total: {total}")

    frame_idx += 1

print(f"\nDone. Final counts: {saved}")
print(f"Total frames: {sum(saved.values())}")
