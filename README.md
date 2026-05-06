# 🚗 Autonomous Line Following with Deep Learning

A real-time autonomous navigation system for the SunFounder Zeus Car using
behavioural cloning. The car learns to follow a track by watching a human
drive — no hardcoded rules, no GPS, just a camera and a trained CNN.

---

## Overview

This project implements a complete Intelligent Cyber Physical System (ICPS)
pipeline:
Human drives in Webots → Camera frames labelled automatically →
CNN trained offline → Model deployed as autonomous controller →
Physical Zeus Car navigates track

**Approach:** Behavioural Cloning (supervised imitation learning)  
**Input:** Single forward-facing camera frame (128×128 grayscale)  
**Output:** Steering command — LEFT, STRAIGHT, or RIGHT  
**Success metric:** 3 consecutive autonomous laps without human intervention

---

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/munimulislam/autonomous-cnn-line-follower.git
cd autonomous-cnn-line-follower
```

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Point Webots to Your venv Python

In Webots → Tools → Preferences → Python command: \path\to\your\project\venv\Scripts\python.exe

Restart Webots after changing this.

---

## Usage

### Step 1 — Collect Training Data

Set the robot controller to `data_collection` in the `.wbt` file, then run
the simulation:

Controls:
UP → straight
LEFT → left turn
RIGHT → right turn
DOWN → brake
S → print current counts
Q → quit

Frames are saved automatically to `controllers/data_collection/training_data/`
with the folder name as the label.

**Target:** ~1000 images per class (left / straight / right)

---

### Step 2 — Train the CNN

Open `notebooks/train.ipynb` and run all cells, or run as a script:

```bash
jupyter notebook notebooks/cnn-line-follow.ipynb
```

The best model is automatically saved to `models/best_model.h5` via
ModelCheckpoint callback.

---

### Step 3 — Run Autonomous Controller

Set the robot controller to `autonomous_drive` in the `.wbt` file.

Run the simulation — the car navigates autonomously.

Console output shows real-time predictions
