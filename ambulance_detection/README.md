# Stage 4: AI Ambulance Detection (YOLO11n + OpenCV)

Dual-model computer vision pipeline combining:
- **General vehicle detection**: Pretrained COCO `models/yolo11n.pt` (`car`, `motorcycle`, `bus`, `truck`).
- **Specialized ambulance detection**: Custom-trained `models/ambulance_best.pt` (single class `0: ambulance`).

## Dataset Information & Attribution

- **Source**: [Roboflow Universe — Indian Ambulance Vehicle Detection (`ambulance-detection-lqq9n-rcyne`, v1)](https://universe.roboflow.com/indian-ambulance-vehical-detection/ambulance-detection-lqq9n-rcyne/dataset/1)
- **License**: **CC BY 4.0** (attribution required; original files preserved in `datasets/roboflow_ambulance_v1/`).
- **Cleaned training copy**: `datasets/roboflow_ambulance_v1_clean/`
  - Merged mixed-case duplicate classes `0 (Ambulance)` and `1 (ambulance)` → `0 (ambulance)`.
  - Removed noisy class `2 (siren)` (`901` annotations).
  - Converted `565` polygon labels to axis-aligned YOLO bounding boxes; clipped `1` out-of-bounds box.
  - Removed `24` genuine duplicate boxes (`IoU >= 0.85`).
  - Final splits: `train` (`3,507` imgs / `4,079` boxes), `valid` (`229` imgs / `279` boxes), `test` (`121` imgs / `147` boxes).

## Training Configuration & Best Epoch

- **Base model**: `models/yolo11n.pt`
- **Dataset**: `datasets/roboflow_ambulance_v1_clean/data.yaml` (`nc: 1`, `names: {0: ambulance}`)
- **Settings**: `epochs=30` (stopped by user at Epoch 21 after **20 completed epochs**), `imgsz=416`, `batch=4`, `device=cpu`, `workers=2`, `patience=10`, `cache=False`
- **Best epoch** (selected by highest `mAP50-95`): **Epoch 19**
  - Epoch 19 CSV metrics: `Precision=0.8026`, `Recall=0.7577`, `mAP50=0.8184`, `mAP50-95=0.5766`
- **Installed model location**: `models/ambulance_best.pt` (`26,542,819` bytes; original checkpoint preserved at `training_runs/ambulance_yolo11n/weights/best.pt`).

## Evaluation Results (Epoch 19 `best.pt`)

| Split | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **Validation** | `229` | `0.8057` | `0.7581` | `0.8187` | `0.5770` |
| **Untouched Test** | `121` (`147` instances) | `0.7489` | `0.6696` | `0.7463` | `0.5427` |

- Sample annotated test predictions: `training_runs/ambulance_yolo11n_test_samples/` (`12/12` sample images detected).
- Evaluation artifacts: `training_runs/ambulance_yolo11n_val/` and `training_runs/ambulance_yolo11n_test/`.

## How to Run Detection

```powershell
cd "d:\AI TRAFFIC SYSTEM\SmartTrafficAI"
.\venv\Scripts\Activate.ps1
cd ambulance_detection

# On a single image
python video_processor.py --image path\to\image.jpg --save

# On a recorded video (always saves valid .mp4 output)
python video_processor.py --video test_videos\University_and_King_Intersection_(KW).webm --save

# On live webcam
python video_processor.py --webcam --camera-index 0
```

Press **`q`** or **`Esc`** to stop safely.

- Ordinary vehicles (`car`, `bus`, `truck`, `motorcycle`) are drawn in blue/orange.
- Confirmed ambulances are drawn in **red** with `AMBULANCE <conf>` and the banner displays `AMBULANCE DETECTED`.
- Consecutive-frame confirmation (`3` frames at `conf >= 0.60`, cooldown `30` frames) prevents single-frame false alarms.
- Confirmed emergency events are saved as timestamped JSON files in `detection_results/`.

## Dashboard Integration

Prepared at `../dashboard/main.py` (FastAPI + WebSocket `/api/status` and `/ws/status`), reading real detection summaries and emergency event JSON files. `emergency_corridor_activation_status` is explicitly reported as `NOT_IMPLEMENTED_YET` until Stage 5 signal preemption is wired in.

## Known Limitations

- **No real ambulance video footage** is included in `test_videos/`; ambulance detection has been verified on untouched **test images** from the Roboflow dataset, not on live/recorded street ambulance video.
- Training stopped at 20/30 completed epochs (best epoch: 19) due to CPU training duration (~15–20 min/epoch on Intel Core i7 8th Gen).
- Source Roboflow dataset contains augmented duplicates and some watermarked stock photos; verify false-positive rate carefully on unseen real-world CCTV footage.
- Not yet connected to Stage 3 RL signal preemption or MQTT.
