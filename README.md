# rPPG-Based Blood Pressure Estimation from Facial Videos

Trying to estimate blood pressure (systolic and diastolic) directly from facial videos using a 3D CNN.

The idea comes from remote photoplethysmography (rPPG). Every heartbeat causes very small changes in skin colour, which can be picked up by a regular camera. These changes contain pulse information that can potentially be used for blood pressure estimation.

I'm building the pipeline step by step, starting with a basic 3D CNN and changing one thing per experiment. Each experiment has its own notebook in `bp_notebooks/`.

## Dataset

Using a subset of [MCD-rPPG](https://huggingface.co/datasets/kyegorov/mcd_rppg) (CC BY 4.0).

The dataset contains facial videos of 600 people recorded using 3 cameras, both before and after exercise. It also includes PPG/ECG signals and health information, including systolic and diastolic BP.

In all experiments I use:

- Front camera only (`FullHDwebcam`)
- Before-exercise recordings only

Notebook 01 (baseline) uses 100 random subjects (`random_state=42`). From notebook 02 onwards I use all 600 subjects.

Each video is about 3 minutes long (~5400 frames at 30 fps). I only use the first part of each video: 10 clips (~43 s) per subject in the baseline and 5 clips (~21 s) with 600 subjects, to keep RAM usage manageable.

The dataset is not included in this repo. The notebook downloads the required files from Hugging Face.

## Pipeline

1. **Data loading:** Downloads `db.csv` and the selected videos from Hugging Face.

2. **Face cropping:** Detects the face in the first frame (OpenCV Haar cascade in the baseline, MediaPipe from notebook 02). The bounding box is enlarged by 20% to include the forehead and cheeks. The same crop is used for all frames and resized to 72×72.

3. **Clip generation:** Each video is divided into clips of 128 frames (max 10 clips per subject in the baseline, 5 from notebook 02). Each clip is assigned that subject's SBP and DBP values.

4. **Normalization:** Subtracts the temporal mean of each pixel to remove static facial information and retain colour changes over time. The clip is then scaled using its standard deviation. BP labels are normalized using training-fold statistics only.

5. **Model:** A small 3D ResNet with an initial convolutional layer, followed by 5 residual blocks (16 to 128 channels). This is followed by global average pooling, dropout and a linear layer that predicts SBP and DBP.

6. **Training:** Uses L1 loss and AdamW with a learning rate of 1e-3 and weight decay of 1e-2. Batch size is 8 and training runs for 15 epochs. Mixed precision and random horizontal flipping are also used.

7. **Evaluation:** Uses subject-wise 5-fold cross-validation with `GroupKFold`. All clips from a subject stay in the same fold, so the model does not see the same person in both training and testing. Clip predictions are averaged per subject before calculating MAE.

I also calculate a baseline by predicting the mean BP of the training subjects for every test subject.

## Results

Subject-wise 5-fold cross-validation. MAE in mmHg (lower is better). Baseline = predicting the mean BP of the training subjects for everyone.

| # | Experiment | Subjects | Face crop | SBP MAE | DBP MAE | Baseline SBP | Baseline DBP | Train time (T4) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 01 | 3D ResNet (5 blocks) | 100 | Haar | 14.86 | 10.15 | 12.64 | 8.62 | ~20 min |
| 02 | Same model, more data | 600 | MediaPipe | 11.58 | 7.36 | 11.27 | 7.05 | ~58 min |

**01 (baseline):** worse than the mean baseline by about 2 mmHg. Train loss went from 0.80 to 0.40 but test error didn't improve, so the model was overfitting with only ~80 training subjects per fold.

**02 (600 subjects):** still slightly worse than the baseline on average, but the gap dropped from ~2 mmHg to ~0.3 mmHg, so more data mostly fixed the overfitting. In 3 of 5 folds the SBP MAE was a bit below the baseline. Train loss only went from 0.80 to ~0.70 and was still going down after 15 epochs, so the model probably needs to train longer now. That's the next experiment (early stopping with more epochs).

The baselines differ between the two rows because they are computed on different subjects, so each model should be compared with the baseline in its own row.

## Next Experiments

- [ ] Add early stopping using a validation split within each training fold (and train for more epochs).
- [x] Increase the number of subjects (100 -> 600).
- [ ] Try predicting the rPPG waveform first using PPG ground truth, followed by BP estimation.
- [x] Try MediaPipe for face detection.
- [ ] Compare with other models: PhysNet, PhysFormer and Mamba-based models.

## Running the Notebooks

Made on Kaggle with a T4 GPU and internet enabled.

```bash
pip install -r requirements.txt
```

Run each notebook from top to bottom.

Approximate times:
- Baseline (01): face cropping ~6 min for 100 videos, 5-fold training ~20 min.
- 600 subjects (02): download + face cropping ~1 hour, 5-fold training ~58 min (~12 min per fold).

Things I ran into with notebook 02:
- 600 videos (~89 MB each) don't fit in Kaggle's 20 GB output folder, so each video is downloaded, cropped and deleted one at a time.
- The old MediaPipe version doesn't install on Kaggle's Python anymore, so the notebook uses the newer MediaPipe Tasks API.
- Loading MediaPipe and PyTorch in the same session crashed the kernel when training started. I restarted and trained on the saved face crops without loading MediaPipe. Next time I'll keep cropping and training in separate notebooks.

## Reference

K. Egorov et al., "Gaze into the Heart: A Multi-View Video Dataset for rPPG and Health Biomarkers Estimation", ACM Multimedia 2025.

[Paper](https://arxiv.org/abs/2508.17924)
