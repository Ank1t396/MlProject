# Stage 6 Report: Denoising variants with the tuned Random Forest

The tuned model uses a uniform class prior and minimum leaf size 5. The baseline model numbers are from results/integration/integration_summary.csv.

These results use the true beat positions from the database (the "groundtruth" rows). So missed peaks and false detections are 0 by design. They do not show how good the R-peak detector is.

## 1. Results

### A) Each variant, tuned model (mean of 3 forest seeds)

| Variant | Accuracy (%) | Macro-F1 [95% CI] | S Sensitivity (%) | S Precision (%) | S-Class F1 | V-Class F1 | Missed Peaks | False Detections |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **none** | 88.78 | 0.467 [0.405, 0.553] | 8.3 | 22.4 | 0.120 | 0.791 | 0 | 0 |
| **bandpass** | 82.92 | 0.419 [0.334, 0.527] | 13.4 | 22.2 | 0.167 | 0.603 | 0 | 0 |
| **wavelet** | 88.34 | 0.457 [0.390, 0.543] | 7.9 | 24.9 | 0.120 | 0.760 | 0 | 0 |
| **emd** | 85.42 | 0.419 [0.336, 0.524] | 10.7 | 24.4 | 0.148 | 0.606 | 0 | 0 |
| **highpass** | 83.32 | 0.421 [0.334, 0.536] | 12.8 | 23.7 | 0.166 | 0.610 | 0 | 0 |
| **lowpass** | 88.07 | 0.459 [0.393, 0.543] | 8.4 | 19.6 | 0.116 | 0.774 | 0 | 0 |

### B) Where the true S beats went, 'none' variant (seed 1 only)

Total true S beats in DS2: 1,836

- Predicted N: 1,635 (89.1%)
- Predicted S: 158 (8.6%)
- Predicted V: 34 (1.9%)
- Predicted F: 9 (0.5%)
- Predicted Q: 0 (0.0%)

## 2. Questions and answers

### Does the tuned model learn S, and what does it cost?

Not supported. It finds a few more S beats, but it has not learned the class.

For 'none', baseline to tuned (3 seed means):

- S sensitivity: 2.4% to 8.3%
- S precision: 40.7% to 22.4%
- S F1: 0.046 to 0.120
- Overall accuracy: 92.49% to 88.78%
- V F1: 0.794 to 0.791 (almost the same)
- Macro-F1: 0.457 to 0.467

So V performance is kept, but overall accuracy drops.

### Do the denoising conclusions still hold?

Partly supported.

V F1 difference from 'none', with 95% interval:

- wavelet: -0.029 [-0.088, +0.001], not clear
- lowpass: -0.019 [-0.074, +0.016], not clear
- bandpass: -0.169 [-0.285, +0.011], not clear
- highpass: -0.158 [-0.268, +0.025], not clear
- EMD: -0.169 [-0.282, -0.025], clear

Bandpass, highpass and EMD all give lower V F1, but only for EMD does the interval exclude zero. No variant has a clear macro-F1 difference from 'none'. "Not clear" does not prove that there is no effect.

### Is any S F1 difference between variants clear?

No. All the 95% intervals for S F1 differences from 'none' include zero.

### Is S performance concentrated in a few patients?

Supported. Patient 232 has 1,381 of the 1,836 true S beats (75.2%). Patients 232, 222 and 202 together have 89.6%. In seed 1, only 4 of patient 232's S beats were found, and 117 of the 158 correct S predictions came from patient 222.

## 3. Limitations

- There are only 22 test patients in DS2.
- The settings were chosen by 3-fold cross-validation on the 22 DS1 patients, which is a weak basis.
- The uniform prior gives rare classes more weight. Here S sensitivity went up, while S precision and overall accuracy went down.
- No noise-stress test and no other database was tried.
