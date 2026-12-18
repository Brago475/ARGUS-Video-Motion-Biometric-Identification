# ARGUS: Motion Biometric Identification

ARGUS identifies a moving person from video using the eye and matches that person across videos. It tracks every person, finds and grades their eyes, keeps the clearest eye pictures, checks that the iris is visible, identifies the person, and searches other videos for the same person.

This project continues *ARGUS: A VLM-Driven Multimodal Iris Recognition System* (Machena and Mardi), which identified people from still eye images, and extends it to video of people in motion.

**Authors:** James W. Mardi, Jose Machena, Kuan Huang (Faculty Mentor)
Dorothy and George Hennings College of Science, Mathematics and Technology, Kean University, Union, NJ, USA

## Pipeline

1. **Person tracking:** YOLOX-S finds every person, and a ByteTrack-style tracker keeps one ID per person.
2. **Eye capture:** MediaPipe Face Mesh finds both eyes. Each eye picture is graded high, medium or low on iris size, openness, head turn, sharpness and gaze.
3. **Best pictures:** the five best pictures of each eye are kept from the person's whole time in view.
4. **Iris check:** At-UNet, carried over from ARGUS unchanged, must find a round, centered iris.
5. **Identification:** a ResNet50 trained with ArcFace turns each eye into a 512-number signature. The kept pictures are averaged per eye, and the two eye scores are averaged into one match score.
6. **Decision:** the application decides same or different only when both irises are at least 10 pixels wide, or the score is at least 0.95. Otherwise it reports that there is not enough eye detail.

## Datasets

All results use public research datasets. No dataset files are included in this repository.

| Dataset | Role | People | Iris (px) |
|---|---|---|---|
| RAVDESS | Train and test | 24 | 29.7 |
| MEAD | Train and test | 39 | 36.5 |
| CREMA-D | Train and test | 91 | 11 |
| VidTIMIT | Train and test | 43 | 13 |
| ChokePoint | Test only | 54 | 6 to 9 |

People were split 70/10/20 into training, validation and testing with a fixed seed, so every test person was unseen during training. The final model was trained on 59,827 eye pictures of 140 people on a Kaggle Tesla T4 GPU.

## Results

| Test | Result |
|---|---|
| Identification, 39 unseen people | Rank-1 91.7% (95% CI 81.2% to 99.2%), EER 1.97% |
| Eye area vs. iris only (47 people) | Rank-1 86.5% vs. 60.1% |
| Five pictures per eye vs. one | EER 1.86% vs. 2.57% |
| Motion blur at 10% / 40% | Rank-1 91.6% / 56.8% |
| ChokePoint, two doorways a month apart | Rank-1 18.3% (chance about 2% to 4%); 2 of 17 accepted matches correct |
| Speed on ChokePoint, CPU only | 1.07 to 1.44 times real time |

- At video resolution, the whole eye area identifies people better than the iris alone.
- On far surveillance video, the iris is too small for reliable decisions, which is why the application uses the 10-pixel rule.
- Four deblurring methods were tested and not kept: NAFNet (GoPro), NAFNet fine-tuned on ARGUS eye pictures, SCUNet, and multi-frame fusion. None recovered detail that was not in the video.
- On new phone videos recorded at Kean University, ARGUS ranked the correct person first for both people but declined to confirm, because of small irises and lighting and contrast that differed from the training video.

## Application

The application has a React and TypeScript interface built with Vite, and a FastAPI backend. The backend loads the trained model once and runs every step on uploaded video without retraining.

- **Workspace:** the video with tracking, eye pictures, iris marks, checks and time per step
- **Compare:** two people side by side, eye by eye
- **Library:** every uploaded video with its location label
- **Reports:** the success score and results across uploads

People receive automatically assigned IDs, never names. The Ask ARGUS assistant (Qwen3.5, 9B, through Ollama) calls the same tools as the buttons and does not identify anyone itself.

## Repository Structure

| Folder | Purpose |
|---|---|
| `pipeline/` | Tracking, eye capture, quality grading, iris check, matching |
| `models/` | Person detector, segmenter, embedder and model loading |
| `loaders/` | Dataset readers for RAVDESS, MEAD, CREMA-D and VidTIMIT |
| `training/` | Identification model and restorer training (Kaggle) |
| `experiments/` | Evaluation protocol, blur tests and success score |
| `scripts/` | Command-line tools for captures, experiments and runs |
| `reporting/` | Figures and report notebooks built from saved results |
| `backend/` | FastAPI server, jobs, storage and assistant |
| `app/` | React and TypeScript interface |
| `configs/` | All settings in YAML |
| `notebooks/` | First ARGUS notebook (Colab, V3.0) |

## Limitations

ARGUS is a research prototype. The person must be within a few meters of the camera, and more testing is needed on small irises, different contrast and color settings, more places and cameras, and real-world situations. The test set has 39 people, so confidence intervals are wide. Speed was measured on a CPU only.

## Ethics

All training and benchmark results use public research datasets, used under their own terms. The new phone videos show two adults who are members of the research team or volunteers, and both agreed to be recorded. ARGUS can name the wrong person: on far surveillance video, without the size rule, most accepted matches were wrong. Its results should never be used to make decisions about a person without human review.

## Future Work

- Run fully on a GPU and measure the speedup
- Add a live mode that tracks people continuously as video arrives
- Test on a larger and more varied dataset
- Fine-tune At-UNet on eye pictures from video
- Run the ChokePoint evaluation again with the 10-pixel rule