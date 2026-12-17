# SunDog

Autonomous multi-agent maintenance system for utility-scale photovoltaic (PV) arrays. Project SunDog pairs an aerial thermal inspection drone with a two-stage ground intervention unit (a delivery rover and a lightweight panel cleaning bot), coordinated through a local MQTT and ROS 2 communication stack.

ROS2 Jazzy Setup Complete and environment is setup


---
### Recent most Change
```
Updadted system and data flow has been established and the devices(system+raspi5) has been connected and is in sync with both.
the 2d curricullum is updated to 3d and is working properly
the ml model is being trained and is fine tuned.
```
---

## System Architecture

The pipeline operates as an automated closed loop that screens aerial thermal anomalies, dispatches ground hardware only when warranted, and uses physical cleaning outcomes to label new training data.

### 1. Aerial Scout Node
A quadcopter running ArduPilot executes autonomous waypoint grid flights over the PV array. An onboard companion computer captures synchronized thermal arrays and RGB frames, publishing telemetry and candidate hotspot coordinates to the local edge server over MQTT.

### 2. Trained Anomaly Comparison Engine
Incoming thermal and RGB frames are evaluated by trained ML models on the local edge server instead of a hand-coded physical simulation.
* **Baseline Comparison:** Candidate hotspots are compared against learned healthy-panel distributions and trained defect classifiers to separate true thermal faults from transient environmental artifacts (cloud shadows, glare, reflections).
* **Dispatch Gating:** Only anomalies exceeding the model's confidence and severity thresholds trigger a physical ground dispatch command with target array coordinates.

### 3. Two-Stage Ground Intervention
Utility-scale PV modules sit 0.5m to 1.5m above ground on tilted racking and use 3.2mm tempered glass that cannot support heavy point loads. Ground maintenance is split into two separate platforms to match this constraint:
* **Delivery Rover:** A ROS 2-enabled ground transporter operating strictly in the aisles between panel rows. It handles outdoor localization, obstacle avoidance, row alignment, and deployment/retrieval of the cleaning unit.
* **Mini Cleaning Bot:** A lightweight, panel-surface crawler carried by the delivery rover and deployed onto the glass to clear localized soiling using a ramp mechanism. Mechanical and control design for this subsystem is deferred until the Delivery Rover is validated.

### 4. Closed-Loop Verification and Auto-Labeling
Once the cleaning cycle completes and the mini bot is retrieved, the aerial node runs a verification pass over the same coordinates. Comparing pre-cleaning and post-cleaning thermal states produces physical ground-truth labels:
* **Thermal anomaly resolved:** Labeled as **surface soiling**.
* **Thermal anomaly persists:** Labeled as **structural or electrical degradation** (such as silicon micro-cracks or cell failure).

These verified samples feed back into the vision training dataset to iteratively refine model performance without manual annotation.

---

## Simulation and Training Pipeline

Before fabricating hardware, control policies and multi-agent behaviors are trained and verified in GPU-accelerated physics simulation.
* **Target Training Frameworks (Evaluating):** MuJoCo (MJX / MuJoCo Playground) or NVIDIA Isaac Lab (Isaac Sim) for reinforcement learning (RL), imitation learning, and sim-to-real policy transfer.
* **Mechanical CAD Pipeline:** Assemblies designed in SolidWorks and exported to URDF/MJCF/USD formats for kinematic, contact, and actuator validation prior to 3D printing and machining.
* **Training Scope:** Delivery rover navigation and aisle alignment, deployment mechanism actuation, and multi-agent task handoffs.

---

## Technical Stack

### Software and Middleware
* **Robotics Middleware:** ROS 2 (Jazzy)
* **Messaging:** Local Mosquitto MQTT Broker
* **ML and Computer Vision:** PyTorch, OpenCV
* **Simulation and Training:** MuJoCo / NVIDIA Isaac Lab (selection in progress), SolidWorks (CAD)
* **Flight Firmware:** ArduPilot (MAVLink over UART)

### Target Hardware (Draft BOM, Pending Final Lock)
* **Aerial Node:** S500 Quadcopter frame with Pixhawk 2.4.8, Raspberry Pi Zero 2 W companion SBC, MLX90640 I2C thermal array ($32 \times 24$), Raspberry Pi RGB camera.
* **Ground Delivery Rover:** Rugged outdoor chassis, NVIDIA Jetson Nano or Raspberry Pi 4 (high-level ROS 2 compute), ESP32-S3 (low-level PWM, encoder interrupts, actuation), Slamtec RPLIDAR S3, H-RTK F9P GNSS, GY-91 IMU.
* **Mini Cleaning Bot:** TBD (lightweight panel crawler, scheduled for Phase 2).
* **Central Edge Station:** Local CUDA-enabled workstation running MQTT, ML inference/training, and physics simulation.
* **Validation Testbed:** Bench-scale polycrystalline PV panels equipped with switchable 12V polyimide heating elements for repeatable hotspot generation.

---

## Current Project Status

The project has pivoted away from a physics-based Digital Twin to a fully data-driven ML comparison architecture paired with sim-to-real policy training.

### Completed
* Core multi-agent workflow and closed-loop verification architecture defined.
* Ground intervention split into a Delivery Rover + Mini Cleaning Bot topology.
* College lab hardware inventory audited across ADAPT, SMARTS, and IOT labs.

### In Progress
* Finalizing the Bill of Materials (lab-sourced components vs. external procurement).
* Selecting the primary simulation and training backend (MuJoCo vs. NVIDIA Isaac Lab).
* Defining the trained comparison model architecture for thermal/RGB hotspot screening.

### Next Milestones
1. Lock final BOM and initiate external component procurement.
2. Complete Delivery Rover CAD assembly in SolidWorks and export simulation assets.
3. Build the simulation environment and begin policy/model training.
4. Stand up the local MQTT + ROS 2 communication pipeline on bench hardware.
5. Fabricate, assemble, and test the Delivery Rover before transitioning to the Mini Cleaning Bot.