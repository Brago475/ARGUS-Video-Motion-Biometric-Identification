# ARGUS-Video changelog

Each version lists what changed and the results it moved. Every run's summary.json records the
version that produced it.

## 1.3.0 (2026-11-20)
- Capture keeps watching a person after their set is complete and replaces kept pictures with
  better ones until the person leaves, so the final set is the best of the whole walk.
- Pictures per eye raised from 3 to 5, from the K sweep.
- Each person records when their first complete set was ready (ready_s), for fast results in the app.
- summary.json records the version and capture settings.
- Results: pending (P1E_S1 to P1L_S1 rerun against 1.2).

## Experiments, 2026-11-17 to 2026-11-19 (no pipeline change)
- Proposal experiments A to E rerun with the run 2 model: 91.68% Rank-1, 1.97% EER on all test datasets.
- K sweep, 1 to 10 pictures per eye: K = 5 chosen; Rank-1 flat, EER and TAR improve up to 5.
- ChokePoint portal 1 vs portal 2, a month apart: 18.3% cross-location Rank-1.
- Deblurring tried four ways (GoPro NAFNet, fine-tuned restorer, SCUNet, multi-frame fusion).
  None recovers iris detail on ChokePoint; not added to the pipeline.

## 1.2.0 (2026-11-06)
- Run 2 model (eye area, trained with MEAD) becomes the main model.

## 1.1.0 (2026-11-05)
- Iris check with At-UNet and an absolute sharpness floor: wrong people accepted on
  P1E_S1 to P1L_S1 cut from 17 to 0.
- Connected run (scripts/run_argus.py): one flow from video to subject.

## 1.0.0 (2026-10-30)
- First end-to-end ChokePoint flow: YOLOX tracking, eye capture per person, iris segmentation,
  matching across locations.