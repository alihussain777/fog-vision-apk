# Fog Vision (Native Offline Android APK)

A 100% native Android app (Kotlin + CameraX + OpenGL ES 2.0 + on-device MediaPipe EfficientDet AI) — **not a WebView wrapper**, and **no `INTERNET` permission**.

## Features
- **Clean Start Screen** with a simple **Start Fog Vision** button (no third-party branding or external links).
- **Real-time Fog Dehazing (GPU OpenGL ES 2.0)**:
  - Presets: **Dense Fog** (default), **Light Fog**, **Lane Assist**, **Night Boost**, **Cartoon**, **Off**
  - **Compare** mode with draggable raw vs enhanced split line
  - **Tune** panel with sliders for all 13 algorithm parameters (saved locally)
  - Pinch-to-zoom (1x–6x), drag pan, tap to toggle UI, auto-hide after 8s, screen kept awake
- **Offline AI Vehicle Detector & Distance Estimator**:
  - Bundled **EfficientDet-Lite2** (high accuracy) + **EfficientDet-Lite0** (fast mode)
  - Fast fog-stretch contrast boost before AI inference + alternating **2x center zoom scan** for distant vehicles
  - **Red / Green bounding blocks**: Red when closer than threshold (default `20m`, adjustable `8m–45m`) or approaching rapidly; Green when safe
  - **Distance in meters** using real CameraX sensor FOV + angle-weighted width/height fusion + temporal smoothing + calibration slider
  - **Big Car vs Small Car** classification (`SMALL CAR`, `BIG CAR`, `TRUCK`, `BUS`, plus optional `BIKE`, `CYCLE`, `PERSON`)
  - Nearest-vehicle HUD summary bar + works on both **live camera** and **Test with Photo**
- **Offline Feedback**:
  - Star rating + category + message + optional contact
  - Saved privately on-device as JSON, plus optional Android **Share** button

## How to Build the APK with GitHub Actions (Zero Local Downloads)
1. Create a new GitHub repository (public or private).
2. Upload this project folder (including `.github/workflows/build-apk.yml`).
   - *Tip: Even if you skip uploading `app/src/main/assets/*.tflite`, the GitHub Actions workflow automatically downloads them during build.*
3. Open the **Actions** tab in your GitHub repository.
4. Click **Build Fog Vision APK** (runs automatically on push, or click **Run workflow**).
5. When it turns green (~3–5 minutes), download the **`FogVision-APK`** artifact and extract **`FogVision.apk`**.
6. Transfer `FogVision.apk` to your Android phone and install it. Works 100% offline!
