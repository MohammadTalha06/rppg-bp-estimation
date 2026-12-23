# rPPG-Based Blood Pressure Estimation from Facial Videos

Trying to estimate blood pressure (systolic and diastolic) directly from facial videos using a 3D CNN.

The idea comes from remote photoplethysmography (rPPG). Every heartbeat causes very small changes in skin colour, which can be picked up by a regular camera. These changes contain pulse information that can potentially be used for blood pressure estimation.

This is my first attempt at building the pipeline, starting with a basic 3D CNN model. I'll add more experiments as I work on it.

## Dataset

Using a subset of [MCD-rPPG](https://huggingface.co/datasets/kyegorov/mcd_rppg) (CC BY 4.0).

The dataset contains facial videos of 600 people recorded using 3 cameras, both before and after exercise. It also includes PPG/ECG signals and health information, including systolic and diastolic BP.

For this experiment, I used:

- 100 randomly selected subjects (`random_state=42`)
- Front camera only (`FullHDwebcam`)
- Before-exercise recordings only

The dataset is not included in this repo. The notebook downloads the required files from Hugging Face.

## Pipeline

1. **Data loading:** Downloads `db.csv` and the selected videos from Hugging Face.

2. **Face cropping:** Uses OpenCV Haar Cascade to detect the face in the first frame. The bounding box is enlarged by 20% to include the forehead and cheeks. The same crop is used for all frames and resized to 72×72.

3. **Clip generation:** Each video is divided into clips of 128 frames, with a maximum of 10 clips per subject. Each clip is assigned that subject's SBP and DBP values.

4. **Normalization:** Subtracts the temporal mean of each pixel to remove static facial information and retain colour changes over time. The clip is then scaled using its standard deviation. BP labels are normalized using training-fold statistics only.

5. **Model:** A small 3D ResNet with an initial convolutional layer, followed by 5 residual blocks (16 to 128 channels). This is followed by global average pooling, dropout and a linear layer that predicts SBP and DBP.

6. **Training:** Uses L1 loss and AdamW with a learning rate of 1e-3 and weight decay of 1e-2. Batch size is 8 and training runs for 15 epochs. Mixed precision and random horizontal flipping are also used.

7. **Evaluation:** Uses subject-wise 5-fold cross-validation with `GroupKFold`. All clips from a subject stay in the same fold, so the model does not see the same person in both training and testing. Clip predictions are averaged per subject before calculating MAE.

I also calculate a baseline by predicting the mean BP of the training subjects for every test subject.

## Results

Subject-wise 5-fold cross-validation on 100 subjects. Errors are in mmHg.

| Experiment | SBP MAE | DBP MAE |
|---|---:|---:|
| 3D ResNet (5 blocks) | 14.86 | 10.15 |
| Mean prediction baseline | 12.64 | 8.62 |

The model currently performs worse than the mean baseline.

Training loss decreased from 0.80 to 0.40 (normalized units), but test performance did not improve much. Looks like the model is overfitting, probably because there are only around 80 training subjects in each fold.

A few observations:
- Fold 1 performed noticeably better than the average across all 5 folds.
- DBP has a smaller spread than SBP in this subset.

## Next Experiments

- [ ] Add early stopping using a validation split within each training fold.
- [ ] Increase the number of subjects to 300+.
- [ ] Try predicting the rPPG waveform first using PPG ground truth, followed by BP estimation.
- [ ] Try MediaPipe for face detection.
- [ ] Compare with other models: PhysNet, PhysFormer and Mamba-based models.

## Running the Notebook

The notebook was made on Kaggle using a T4 GPU with internet enabled.

Install requirements:

```bash
pip install -r requirements.txt
```

Run the notebook from top to bottom.

Approximate execution times:
- Face cropping: 6 minutes for 100 videos.
- 5-fold training: around 20 minutes on a T4 GPU.

## Reference

K. Egorov et al., "Gaze into the Heart: A Multi-View Video Dataset for rPPG and Health Biomarkers Estimation", ACM Multimedia 2025.

[Paper](https://arxiv.org/abs/2508.17924)
