# ARGUS-Video: Motion-Aware Biometric Identification

Identify a moving person from video using the iris, quickly, and match that person to another video of the same person.

Continuation of ARGUS: A VLM-Driven Multimodal Iris Recognition System.

## Pipeline
1. Frame capture: take pictures from the video at a fixed rate
2. Eye detection: locate and crop both eyes (MediaPipe)
3. Quality grading: sharpness, iris size, and eye openness, graded high, medium, or low
4. Enhancement: deblur and upscale low-quality frames (NAFNet, Real-ESRGAN)
5. Iris analysis: segmentation (At-UNet) and identity signature (ResNet50 + ArcFace)
6. Matching and search: combine the best frames and search enrolled videos (FAISS)
7. Agent: Qwen3-VL explains results in the application

## Repository Structure
| Folder | Purpose |
|---|---|
| `pipeline/` | Core steps: frames, eye detection, quality, enhancement, matching |
| `scripts/` | Command-line tools that run the pipeline |
| `training/` | Model training (runs on Kaggle) |
| `backend/` | API that runs on the server |
| `app/` | User interface |
| `gpu_worker/` | Optional GPU worker for live testing |
| `docs/` | Research log and figures |

## Quick Start (server)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/grade_video.py data/your_video.mp4 --relaxed-size
```

## Status
- [x] Repository structure
- [x] Frame capture, eye detection, and quality grading
- [ ] Enhancement
- [ ] Identification model
- [ ] Matching and search
- [ ] Application
