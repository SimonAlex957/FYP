# AI-Assisted Speed Climbing Analysis

A Python computer-vision project for analysing speed-climbing wall images and videos. It combines:

- Pose estimation and object tracking with a YOLO pose model.
- Roboflow hold detection through a hosted inference workflow.
- Colour and area filtering to isolate red, large hand holds.
- Homography-based matching of detected holds to the fixed IFSC speed-wall hold map.
- Video and image overlays that show detected holds, known route positions, and matching reports.

The project is designed for the same camera angle and route conventions used in the included sample data.

## Features

- Detect and track climber pose keypoints in a video.
- Detect climbing holds in an image through a Roboflow workflow.
- Filter detections to red holds that are larger than the median detected hold size.
- Match detected hand holds to 20 known hand-hold coordinates.
- Project known foot holds into the image using the fitted homography.
- Produce annotated images, JSON reports, pose videos, and hold overlays.

## Project Structure

```text
.
|-- src/
|   |-- frameprocessing/
|   |   |-- hold_detection.py          # Contact-aware hold annotation helpers
|   |   |-- pose_estimation            # YOLO pose estimation/tracking script
|   |   `-- run_hold_workflow.py       # Roboflow workflow API runner
|   |-- knownHandHoldOverlay/
|   |   `-- overlay_known_holds.py     # Full hold pipeline and homography matching
|   `-- roboflowHoldDetection/
|       `-- sortHolds.py               # Hold filtering and overlay generation
|-- KnownHoldLocations/
|   |-- speed_wall_holds.csv           # Known hand and foot hold coordinates
|   `-- plot_speed_wall_coordinates.py # Plot the known route map
|-- inputs/                            # Source images and videos
|-- outputs/
|   |-- RoboflowHoldDetection/         # Hold detection results
|   `-- poseEstimation/                # Pose estimation results and timing data
|-- yolo11m-pose.onnx
|-- yolo11m-pose.pt
|-- yolo26m-pose.pt
`-- yolo26x-pose.pt                    # Used by the pose-estimation script when available
```

## Requirements

- Windows or another environment supported by Python and OpenCV.
- Python 3.10 or newer.
- A CUDA or DirectML-capable setup is optional; CPU execution is also possible.
- A Roboflow API key for the hold-detection pipeline.

The project uses:

- OpenCV
- NumPy
- Ultralytics YOLO
- Roboflow Inference SDK
- Matplotlib

## Installation

From the project root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install ultralytics opencv-python numpy inference-sdk matplotlib
```

Set the Roboflow API key in the current PowerShell session:

```powershell
$env:ROBOFLOW_API_KEY = "your_api_key"
```

For a persistent user-level setting:

```powershell
[Environment]::SetEnvironmentVariable("ROBOFLOW_API_KEY", "your_api_key", "User")
```

Restart the terminal after setting a persistent environment variable.

## Usage

### Run the complete hold-detection pipeline

The default input is `inputs/speed_climb_bad_angle.jpg`:

```powershell
python src/knownHandHoldOverlay/overlay_known_holds.py
```

To process another image:

```powershell
python src/knownHandHoldOverlay/overlay_known_holds.py "C:\path\to\image.jpg"
```

The pipeline:

1. Calls the configured Roboflow workflow.
2. Saves the raw workflow response.
3. Filters and ranks the hold detections.
4. Fits a homography against the 20 known hand holds.
5. Writes the match report and annotated overlay.

### Run only the Roboflow workflow

The workflow runner currently uses `inputs/FarBack.jpg` by default:

```powershell
python src/frameprocessing/run_hold_workflow.py
```

Raw results are written to `outputs/RoboflowHoldDetection/Raw/roboflow_hold_result.json`.

### Filter an existing Roboflow result

```powershell
python src/roboflowHoldDetection/sortHolds.py `
  outputs/RoboflowHoldDetection/Raw/roboflow_hold_result.json `
  inputs/FarBack.jpg `
  outputs/RoboflowHoldDetection/Filtered/speed_wall_hand_holds.json
```

This creates a filtered JSON file and an `speed_wall_hand_holds_overlay.png` image beside it.

### Run pose estimation

The pose script is currently configured for `inputs/NewPB!!!.mp4` and tracks objects while saving the annotated result:

```powershell
python src/frameprocessing/pose_estimation
```

It uses `yolo26x-pose.pt` by default. Ensure that model file is available in the project root, or change the model path inside the script.

The script writes processed pose-estimation videos under `outputs/poseEstimation/`.

### Plot known hold locations

```powershell
python KnownHoldLocations/plot_speed_wall_coordinates.py
```

This creates `KnownHoldLocations/speed_wall_coordinates.png`.

## Outputs

The hold pipeline can generate:

- `outputs/RoboflowHoldDetection/Raw/roboflow_hold_result.json` - complete workflow response.
- `outputs/RoboflowHoldDetection/Filtered/speed_wall_hand_holds.json` - filtered detections.
- `outputs/RoboflowHoldDetection/Filtered/speed_wall_hand_holds_overlay.png` - detected holds drawn on the source image.
- `outputs/RoboflowHoldDetection/Filtered/known_hand_holds_overlay.png` - known and detected hold map.
- `outputs/RoboflowHoldDetection/Filtered/known_hand_holds_report.json` - match statistics and missed/false-positive holds.
- `outputs/poseEstimation/` - tracked pose-estimation videos and processing data.

## Configuration

Important configuration values are defined near the top of the relevant scripts:

- Roboflow workspace and workflow IDs in `src/frameprocessing/run_hold_workflow.py` and `src/frameprocessing/hold_detection.py`.
- Default input and output paths in `src/knownHandHoldOverlay/overlay_known_holds.py`.
- Red-colour threshold and hold-area threshold in `src/roboflowHoldDetection/sortHolds.py`.
- Known hold coordinates in `KnownHoldLocations/speed_wall_holds.csv`.
- The homography match distance in `src/knownHandHoldOverlay/overlay_known_holds.py`.
- The YOLO model and input video in `src/frameprocessing/pose_estimation`.

## Notes and Limitations

- Hold matching assumes a consistent wall coordinate system and a known camera view.
- The workflow requires network access and a valid Roboflow API key.
- Filtering is tuned for red, large hand holds and may need adjustment for different routes or lighting.
- Some scripts use fixed project-relative paths for repeatable experiments.
- Pose-estimation performance depends on the selected YOLO model and available hardware.
