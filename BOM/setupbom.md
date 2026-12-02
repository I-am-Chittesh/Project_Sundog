## Core Rover Electronics Stack (Bench Bring-Up)

| Subsystem | Component to Pull | Role on the Bench | Lab Source |
| :--- | :--- | :--- | :--- |
| **High-Level Brain (Primary)** | Raspberry Pi 5 | Runs Ubuntu Server + ROS 2 (Nav2, SLAM, MQTT client, high-level state machine) | ADAPT (AB3-710, Sl. 30) or IOT (AB3-310, Sl. 87) |
| **High-Level Brain (Backup)** | Raspberry Pi 4 (4GB / 8GB) | Drop-in fallback if Pi 5 units are checked out | ADAPT (AB3-710, Sl. 4), IOT (AB3-310, Sl. 86), or SMARTS (AB3-311, Sl. 64) |
| **Low-Level Real-Time MCU** | ESP32-S3 | Handles deterministic motor PWM, encoder interrupts, PID velocity loops, and future lift limit switches | IOT (AB3-310, Sl. 120) |
| **2D Perception (SLAM)** | Slamtec RPLIDAR S3 (or 360 LiDAR) | Plugs via USB into the Pi to publish live `/scan` topics for obstacle costmaps | ADAPT (AB3-710, Sl. 43) or SMARTS (AB3-311, Sl. 58) |
| **Orientation / Heading** | GY-91 10-DOF IMU (backup: GY-87) | Wired over I2C to the ESP32-S3 for fused odometry and heading stabilization | IOT (AB3-310, Sl. 107 / Sl. 106) |
| **Positioning (GNSS)** | Rover H-RTK F9P (or basic GPS) | USB/UART connection to the Pi to validate NMEA/RTK coordinate parsing and waypoint frames | ADAPT (AB3-710, Sl. 6) or IOT (AB3-310, Sl. 95) |
| **Bench Drive Mockup** | L298N Driver + N25 DC Motor + Rotary Encoder | Cheap bench load wired to the ESP32-S3 strictly to prove `/cmd_vel` to actual shaft RPM and `/odom` feedback before real motors exist | IOT (AB3-310, Sl. 117, 109) & SMARTS (AB3-311, Sl. 71) |
| **Bench Power** | Lab Power Supply Kit | Clean 5V/12V bench rails so you are not fighting LiPo packs during initial software bring-up | SMARTS (AB3-311, Sl. 56) |
