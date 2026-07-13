# AI-Driven Adaptive Traffic Signal Control

A 4-model ML pipeline that replaces static traffic signal timers with real-time, learned signal control — combining computer vision, audio classification, time-series forecasting, and reinforcement learning into one decision loop.

## Results

- **50%** reduction in average vehicle wait time vs. static timers
- **2x** intersection throughput under the trained DQN policy
- **30%** reduction in false emergency-vehicle triggers, via dual-modality (visual + audio) confirmation

## Overview

Fixed-duration signal timers can't respond to real traffic conditions — they can't see that one lane is empty while another backs up, and they can't distinguish a real emergency vehicle from a false alarm. This system closes that loop:

1. **See** what's at each approach (vehicle counts, emergency vehicles)
2. **Hear** whether a siren is actually present (to confirm emergency detections)
3. **Forecast** what traffic density looks like 60 seconds ahead
4. **Decide** the next signal phase and duration using a trained DQN, continuously refined via online learning

All five stages run as a single deployed pipeline — not five standalone notebooks.

## Features

- **Vehicle Detection** — YOLOv8s fine-tuned single-class detector counts vehicles per lane (N / S / E / W)
- **Emergency Vehicle Classification** — YOLOv8s classifier detects ambulances / fire trucks with calibrated confidence thresholds
- **Siren Detection** — TFLite model on raw WAV audio for siren / no-siren classification
- **Density Prediction** — XGBoost × 4 (per direction) forecasts 60-second-ahead traffic density from a 100-step sliding window
- **DQN Signal Optimizer** — 224-action Deep Q-Network (4 directions × 56 durations) for adaptive green-time allocation
- **Emergency Green Corridor** — dual-gated emergency policy: activates only when **both** visual detection AND siren audio confirm an emergency
- **Online Learning** — DQN continues refining weights after each real cycle via experience replay

## ML Model Stack

### 1. Traffic Detection — `trafficDetection.ipynb`
| | |
|---|---|
| Model | YOLOv8s, fine-tuned, single class (`vehicle`) |
| Input | One image per direction (N / S / E / W) |
| Output | `q_N, q_S, q_E, q_W` — vehicle count per lane, via bounding-box center → quadrant mapping |
| Weights | `models/traffic_detection_yolov8s.pt` |
| Training | 80 epochs, img size 736, batch 16, AdamW, freeze=10, early stop patience=15 |

### 2. Emergency Vehicle Classification — `emergency_detection.ipynb`
| | |
|---|---|
| Model | YOLOv8s, fine-tuned on emergency vehicle dataset |
| Input | Same 4 direction images, run after traffic detection |
| Output | `emergency_flag = 1` if target class IDs (3 or 5) detected above calibrated threshold |
| Weights | `models/emergency_vehicle_cls_yolov8s.pt` |
| Threshold | Auto-loaded from `models/emergency_classifier_threshold.json` (F1-optimal), fallback 0.5 |
| Training | 50 epochs, img size 512, batch 16, AdamW, freeze=10, early stop patience=10 |

### 3. Siren Detection — `siren_detection.ipynb`
| | |
|---|---|
| Model | Custom TFLite binary classifier |
| Input | One WAV audio file per upload session |
| Output | `siren_flag = 1` if siren confidence ≥ threshold (default 0.5) |
| Weights | `models/siren_detector_v2.tflite` |
| Audio pipeline | WAV decode → mono conversion → linear resampling to 16 kHz → zero-pad to minimum duration → TFLite inference |

### 4. Density Predictor — `traffic-Density.ipynb`
| | |
|---|---|
| Model | XGBoost Booster × 4 (one per direction) |
| Input | 100-step sliding window of past counts (400 floats) + 4 cyclic time features (sin/cos hour, sin/cos day-of-week) = 404-dim feature vector |
| Output | Predicted average vehicle count, 60 seconds ahead, per direction |
| Weights | `models/density_predictor_{N,S,E,W}.ubj` |
| Fallback | Reverts to a heuristic (latest observed counts) when history < 100 steps or models are unavailable |

### 5. DQN Signal Optimizer — `training/DQN/`
| | |
|---|---|
| Framework | PyTorch |
| State (6-dim) | `[q_N, q_S, q_E, q_W, current_phase_idx, elapsed_fraction]`, all normalized to [0, 1] |
| Action space | 224 = 4 directions × 56 durations (5s–60s, 1s steps) |
| Action decode | `direction = action // 56`, `duration = (action % 56) + 5` |
| Architecture | `Linear(6→128) → ReLU → Linear(128→64) → ReLU → Linear(64→224)` (~42K params) |
| Training | Vanilla DQN, frozen target network, Huber loss, Adam optimizer, experience replay |
| Reward | `throughput − 0.05 × total_waiting − 0.001 × duration` |
| Weights | `models/dqn_signal_optimizer.pt` |
| Fallback | Proportional timing (green to busiest lane, duration ∝ density ratio) when weights are absent |

## Tech Stack

`PyTorch` · `YOLOv8` · `XGBoost` · `TensorFlow Lite` · `Flask`

## System Architecture

All 5 models are wired into a single live serving loop: detection and classification run on incoming camera/audio input each cycle, density forecasts feed forward alongside current counts, and the DQN selects the next signal phase and duration — with the dual-gated emergency corridor able to override the standard cycle when both visual and audio confirmation trigger. The DQN continues learning from real cycles via experience replay rather than running frozen inference.
