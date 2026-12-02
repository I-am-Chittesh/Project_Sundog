## Core Rover Electronics Stack (Bench Bring-Up)

| Subsystem | Component to Pull | Lab Source |
| :--- | :--- | :--- | :--- |
| **High-Level Brain (Primary)** | Raspberry Pi 5 | ADAPT (AB3-710, Sl. 30) or IOT (AB3-310, Sl. 87) |
| **High-Level Brain (Backup)** | Raspberry Pi 4 (4GB / 8GB)| ADAPT (AB3-710, Sl. 4), IOT (AB3-310, Sl. 86), or SMARTS (AB3-311, Sl. 64) |
| **Low-Level Real-Time MCU** | ESP32-S3 |IOT (AB3-310, Sl. 120) |
| **2D Perception (SLAM)** | Slamtec RPLIDAR S3 (or 360 LiDAR) |ADAPT (AB3-710, Sl. 43) or SMARTS (AB3-311, Sl. 58) |
| **Orientation / Heading** | GY-91 10-DOF IMU (backup: GY-87) |IOT (AB3-310, Sl. 107 / Sl. 106) |
| **Positioning (GNSS)** | Rover H-RTK F9P (or basic GPS) |ADAPT (AB3-710, Sl. 6) or IOT (AB3-310, Sl. 95) |
| **Bench Drive Mockup** | L298N Driver + N25 DC Motor + Rotary Encoder| IOT (AB3-310, Sl. 117, 109) & SMARTS (AB3-311, Sl. 71) |
| **Bench Power** | Lab Power Supply Kit |SMARTS (AB3-311, Sl. 56) |
