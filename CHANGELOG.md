# ARGUS-Video changelog

Each version lists what changed and the results it moved. Every run's summary.json records the
version that produced it.

## 1.4.0 (2026-12-11)
- App only: when At-UNet finds no iris, the iris check uses the Face Mesh iris landmarks instead
  (a disc at the iris center, cut to the eyelid gap). Set by iris_landmark_fallback in app.yaml;
  tracking.yaml keeps it off, so research runs and all reported results still use At-UNet only.
  Found on a phone video where At-UNet gave a highest iris probability of 0.09 on a clearly
  visible iris (scripts/seg_probe.py); the UBIRIS.v2-trained segmenter does not carry over to new
  cameras and lighting.
- Kept eye pictures record where their iris came from (iris_source: at-unet or face mesh).
- Take picture zooms on the head area when no eye is found, instead of failing. New manual zoom
  route (POST /api/jobs/{id}/zoom) crops a box drawn on the frame at full resolution and runs the
  same eye check.
- Ask ARGUS acts as a tool: no offers, questions or promises at the end of answers; "this" and
  "now" defaults; frame numbers and 1.20 style times; the nearest moment a person is in view; the
  person in view when the selected one is not; saved ID rules; claims of a picture or a video
  change are checked against the tools that ran.
- Success score (scripts/success_score.py, experiments/success.py): 95% confidence intervals by
  resampling test people, CMC, coverage by iris size, and the ChokePoint funnel, built from saved
  results; each run adds a row to history.csv. Shown on the Reports page.
  - Test set, 39 people: Rank-1 91.7% (81.2% to 99.2%), EER 1.97%, TAR at 0.1% FAR 64.7%
    (45.7% to 93.0%); at the match line 0.46, 95.2% of true matches accepted and 1.2% of wrong
    people let through.
  - ChokePoint: tracking finds 200 of 200 people; 97 of 221 tracks get a usable eye; 413 of 8,674
    eye pictures kept, mostly rejected because At-UNet finds no iris.
  - Inside each dataset, a larger iris never lowers accuracy; the pooled curve falls only because
    the small-iris datasets are the easier ones.

## 1.3.1 (2026-11-20)
- Blur floor in the iris check lowered from 8 to 5. Tested on ChokePoint P1E_S1 (entry) and
  P1L_S1 (leave), same match line (0.588):
  - floor 8: usable eye 15/27 entry, 11/26 leave; right person first 1; wrong above line 0
  - floor 5: usable eye 16/27 entry, 12/26 leave; right person first 1; wrong above line 0
  - floor 3: usable eye 16/27 entry, 13/26 leave; right person first 1; wrong above line 2
  Floor 5 gives more people a usable eye with no wrong matches; floor 3 lets wrong matches in.
  Identification on ChokePoint itself does not improve: the eyes carry too little detail.
- Before the change, "too blurry" was the main rejection on P1E_S1 (494 eye pictures, against
  64 kept).
- Cleanup: experiment scripts moved to scripts/archive (kept as the record of what was tried),
  three unused reporting files removed, shared sheet helpers in reporting/eye_sheets.py using
  the pipeline's own sharpness measure.

## 1.3.0 (2026-11-20)
- Capture keeps watching a person after their set is complete and replaces kept pictures with
  better ones until the person leaves, so the final set is the best of the whole walk.
- Pictures per eye raised from 3 to 5, from the K sweep.
- Each person records when their first complete set was ready (ready_s), for fast results in the app.
- summary.json records the version and capture settings.
- Result on ChokePoint P1E_S1 to P1L_S1: identical to 1.2. No ChokePoint person reaches a
  complete set, so watching longer never applies there. The change is for clear video
  (phone demo, app), where sets fill quickly.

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