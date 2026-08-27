# Adaptive Traffic Signal API - Architecture & Production Readiness Report

## Executive Summary
The current system successfully implements a multi-modal ML pipeline (YOLO-based detection, XGBoost density prediction, TFLite siren detection, and DQN signal control) for an adaptive traffic signal. However, transitioning this system from a local, single-intersection prototype to a **stateless, production-grade API for edge devices (like the ESP32)** reveals several critical design flaws.

The most pressing issues relate to **state management**, **inference latency**, and **model coupling**. An ESP32 expects to send a payload (e.g., images, audio, or pre-computed counts) and receive a rapid response (e.g., `{ "direction": "N", "duration": 45 }`). The current architecture struggles with this because it relies on local, in-memory state that will break or interleave when accessed concurrently as a stateless API.

Below is a detailed analysis of the ML pipeline, identified issues, and concrete solutions.

---

## 1. Traffic Detector & Emergency Classifier (`YOLOv8`)

### Current Design
The system runs two separate YOLOv8 models sequentially on the same input frames:
1. `TrafficDetector` uses `traffic_detection_yolov8s.pt` to count vehicles.
2. `EmergencyClassifier` uses `emergency_vehicle_cls_yolov8s.pt` to detect ambulances/fire engines.

### Identified Issues
*   **Performance Bottleneck:** Running two separate YOLO inferences on the same frame(s) doubles the latency. On an edge server or even a mid-range cloud instance, this significantly delays the API response to the ESP32.
*   **Bandwidth & Payload Size:** If the ESP32 is sending raw images to the API over a constrained network (e.g., cellular, LoRa, or weak Wi-Fi), uploading 4 images per cycle will be slow and prone to timeouts.

### Proposed Solutions
1.  **Model Consolidation:** Train a **single** YOLOv8 model that detects both standard vehicles (car, truck, bus, motorcycle) AND emergency vehicles (ambulance, fire truck). This halves the inference time.
    *   *Example:* Update the YOLO dataset to have classes: `0: vehicle`, `1: ambulance`, `2: firetruck`.
2.  **Edge Compute (ESP32-S3/Cam):** Instead of sending images, use an ESP32-CAM (or a connected edge device like a Raspberry Pi) to run a lightweight model (e.g., Haar cascades or a tiny TF-Lite model) locally, and *only send the integer counts and emergency flags* to the API.

---

## 2. Siren Detector (`TFLite` & Audio Pipeline)

### Current Design
The `SirenDetector` takes raw WAV bytes, decodes them using Python's `wave` module, resamples using `numpy`, and computes a mel spectrogram using `librosa` before passing it to a TFLite model.

### Identified Issues
*   **Heavy Dependencies:** `librosa` is notoriously slow and heavy for production APIs. It pulls in `scipy` and `numba`. Computing an FFT/mel-spectrogram in Python during an API request adds unnecessary latency.
*   **Payload Constraints:** Sending raw audio files from an ESP32 over HTTP can be slow and brittle.
*   **Silent Failures in Decoding:** The manual `wave` decoding and down-mixing logic in `_decode_audio` is fragile and can fail silently on non-standard WAV headers from microcontrollers.

### Proposed Solutions
1.  **Pre-compute Features on Edge (Advanced):** If the ESP32 has the capability (e.g., using ESP-DSP), compute the FFT/spectrogram on the microcontroller and send the small feature array.
2.  **Replace Librosa:** If features must be computed on the server, replace `librosa` with a lighter, faster C++ backed library like `torchaudio` or pre-compiled C-extensions, or do the Mel-Spectrogram transform natively in TensorFlow.
3.  **Optimize Audio Format:** Ensure the ESP32 streams raw PCM data instead of full WAV files to avoid header parsing overhead.

---

## 3. Density Predictor (`XGBoost`)

### Current Design
The `DensityPredictor` maintains a `deque` of length 100 (`self._history`) to store the sliding window of traffic counts. It uses this history to generate a 400-element feature vector for the XGBoost model.

### Identified Issues
*   **Critical State Bug for APIs:** `self._history` is a class-level, in-memory state. If you deploy this as an API and multiple ESP32s (representing different intersections) call the endpoint, their traffic histories will mix together in the same `deque`.
*   **Statelessness Violation:** Even for a single intersection, if the API server scales horizontally (e.g., 3 workers behind a load balancer), the history will be fragmented across workers, leading to wildly inaccurate predictions.

### Proposed Solutions
1.  **Externalize State:** Move the sliding window history to a fast in-memory datastore like **Redis**.
    *   *Example:* When an ESP32 calls the API, include an `intersection_id`. The server fetches the last 99 counts for that `intersection_id` from Redis, appends the new count, saves it back, and feeds the 100 steps to XGBoost.
2.  **Client-Side State (Alternative):** Have the ESP32 maintain its own history array and send the entire window in the API payload. (Not recommended due to payload size).

---

## 4. Signal Controller & DQN Reinforcement Learning

### Current Design
The `SignalController` maps lane counts to a normalized 6D state array, selects an action (direction + duration) using a PyTorch DQN, and optionally performs an `online_update` to keep learning.

### Identified Issues
*   **State Tracking (`current_phase`, `elapsed`):** The DQN environment requires `current_phase_idx` and `elapsed_fraction` to construct the state array. Currently, the `ModelController` tries to cache this (`_cached_emergency_override`, etc.), which suffers from the same concurrency/scaling issues as the Density Predictor.
*   **Online Learning in the Request Loop:** Calling `online_update` (which does backpropagation `self._agent.train_step`) during the HTTP request blocks the API response. Backpropagation takes time and will cause API latency spikes.

### Proposed Solutions
1.  **Pass State via API Request:** The ESP32 API request should explicitly state its current condition:
    ```json
    {
      "intersection_id": "main_st_01",
      "lane_counts": {"N": 12, "S": 4, "E": 0, "W": 0},
      "current_active_lane": "S",
      "time_in_current_phase": 45
    }
    ```
    This completely eliminates the need for the server to "remember" what the intersection is doing, making the API truly stateless.
2.  **Asynchronous Online Learning:** Move `online_update` to a background task queue (e.g., **Celery** or **RabbitMQ**).
    *   *Example:* The API responds immediately with the signal duration. A background worker picks up the `(state, action, reward, next_state)` tuple and updates the DQN weights without blocking the ESP32.

---

## 5. API Design & Gunicorn / Flask Configuration

### Current Design
The system uses Flask development server (`app.run`) locally and suggests Gunicorn for production. Models are loaded globally when `ModelController` is instantiated.

### Identified Issues
*   **Memory Duplication (Gunicorn):** If you run Gunicorn with 4 workers (`-w 4`), PyTorch, YOLO, and XGBoost models will be loaded 4 times into memory. This will quickly OOM (Out of Memory) a small server.
*   **Blocking Synchronous Code:** The entire pipeline (`Traffic -> Emergency -> Siren -> Density -> DQN`) runs sequentially and synchronously.

### Proposed Solutions
1.  **Pre-load Models (Gunicorn `--preload`):** Use the `--preload` flag in Gunicorn to load the ML models into RAM once in the master process, and fork them to the workers. This saves massive amounts of memory.
2.  **Async/Await Framework:** Consider migrating from Flask to **FastAPI**. FastAPI is naturally asynchronous, generates Swagger documentation (vital for ESP32 developers to understand the API), and handles JSON validation out of the box using Pydantic.
3.  **API Payload Contract:** Define a strict JSON contract for the ESP32.

#### Example Production API Payload Request
```json
POST /api/v1/signal/decide
{
  "intersection_id": "INT_001",
  "sensors": {
    "counts": {"laneN": 10, "laneS": 2, "laneE": 0, "laneW": 0},
    "emergency_detected_local": false,
    "siren_active_local": false
  },
  "state": {
    "current_phase": "N",
    "elapsed_seconds": 30
  }
}
```

#### Example Production API Payload Response
```json
{
  "action": {
    "direction": "S",
    "duration": 45
  },
  "diagnostics": {
    "mode": "dqn",
    "predicted_density_surge": false
  }
}
```

## Summary Action Plan for Production
1. **Merge YOLO models** into a single multi-class model.
2. **Move state (`_history`, `current_phase`) out of memory** and either into a database (Redis) or require it in the ESP32 payload.
3. **Move RL backpropagation** (`online_update`) to a background queue.
4. **Migrate to FastAPI** for better async handling and data validation, using a unified JSON payload.