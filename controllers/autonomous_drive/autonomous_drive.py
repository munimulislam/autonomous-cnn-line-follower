import os
import numpy as np
import cv2
import tensorflow as tf
from controller import Robot

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "best_model.h5")

LABELS = ["left", "straight", "right"]
IMG_W = 128
IMG_H = 128

BASE_SPEED = 4.0
TURN_FAST = 6.0
TURN_SLOW = 1.5


CONF_THRESH = 0.5

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")
model.summary()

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


def set_speed(left_v, right_v):
    wheel1.setVelocity(left_v)
    wheel3.setVelocity(left_v)
    wheel2.setVelocity(right_v)
    wheel4.setVelocity(right_v)


def get_frame():
    raw = camera.getImageArray()
    img = np.array(raw, dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    gray = cv2.resize(gray, (IMG_W, IMG_H))
    return gray


def predict(frame):
    inp = frame.astype(np.float32) / 255.0
    inp = inp.reshape(1, IMG_H, IMG_W, 1)
    pred = model.predict(inp, verbose=0)[0]
    cls = np.argmax(pred)
    conf = pred[cls]
    return LABELS[cls], conf, pred


action_counts = {"left": 0, "straight": 0, "right": 0, "low_conf": 0}

print("\nAutonomous driving started.")

while robot.step(timestep) != -1:
    frame = get_frame()
    label, conf, all_probs = predict(frame)

    print(label)

    if conf < CONF_THRESH:
        set_speed(BASE_SPEED, BASE_SPEED)

    elif label == "straight":
        set_speed(BASE_SPEED, BASE_SPEED)

    elif label == "left":
        set_speed(TURN_SLOW, TURN_FAST)

    elif label == "right":
        set_speed(TURN_FAST, TURN_SLOW)
