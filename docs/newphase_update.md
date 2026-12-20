# Project SunDog — Phase Documentation: ML-Driven Panel Selection & 2D-to-3D MuJoCo RL Migration

## 1. Phase Objective
Transition Project SunDog’s autonomous navigation stack from a validated **2D Reinforcement Learning (RL)** prototype into a **3D physics-based MuJoCo simulation** using a primitive-shape **proxy rover**. The end-to-end loop connects automated solar array inspection (ML) directly to physics-accurate path planning, obstacle avoidance, and mission outcome reporting (3D RL).

---

## 2. End-to-End Pipeline Architecture

```text
[Solar Panel Dataset]
         │
         ▼
[10x10 Grid Generator Script] ──► Samples 100 random panel images into a virtual 10x10 PV array
         │
         ▼
[ML Analysis Model] ────────────► Evaluates all 100 panels & outputs worst-condition Panel ID (e.g., #47)
         │
         ▼
[Coordinate Mapper] ────────────► Converts Panel ID ──► 3D Target Waypoint (x, y) in MuJoCo world
         │
         ▼
[3D RL Navigation Policy] ──────► Drives proxy rover in MuJoCo (Path Planning + Obstacle Avoidance)
         │
         ▼
[Mission Status Reporter] ──────► Outputs Reach Status: SUCCESS | FAILED (with failure reason)
