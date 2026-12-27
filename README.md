# ECG Denoising and Heartbeat Classification (MIT-BIH)

Authors: Ankit Navnath Gaikwad and Maitreya Chitnis

A student project in MATLAB. We asked one question: **does denoising the ECG before classification improve heartbeat classification?**

In our setup, it did not.

This is a research comparison on a public database. It is not a medical device or a diagnostic tool, and it has not been tested on patients.

## What we did

```mermaid
flowchart LR
  A[ECG record] --> B[Denoise] --> C[Find R-peaks] --> D[Describe each beat] --> E[Random Forest]
```

- MIT-BIH Arrhythmia Database, 44 records (the 4 paced records are left out).
- Trained on 22 records (DS1), tested on 22 other records (DS2), the standard split by de Chazal et al.
- Six variants: none, bandpass, wavelet, EMD, highpass, lowpass.
- Each beat has 184 numbers: 3 RR-interval timings and 181 waveform samples.
- Classes: N (normal), S (supraventricular), V (ventricular), F (fusion). Q is not scored.
- Macro-F1 is the average F1 of the four classes, so rare classes count equally.
- 3 random seeds. 95 % intervals come from resampling the test patients.

## Main results

Labels used here:
- **Supported**: the 95 % interval of the difference excludes zero, or it is a direct count.
- **Suggestive**: the direction is visible, but it could be chance or the cause is not shown.
- **Not established**: we cannot claim it.

Test patients, true (annotated) R-peaks, baseline forest:

| Variant | Accuracy % | Macro-F1 [95 % interval] | V-class F1 |
|---|---|---|---|
| none | 92.49 | 0.457 [0.390, 0.527] | 0.794 |
| bandpass | 87.67 | 0.400 [0.326, 0.498] | 0.613 |
| wavelet | 92.21 | 0.454 [0.383, 0.528] | 0.783 |
| emd | 89.35 | 0.407 [0.331, 0.497] | 0.651 |
| highpass | 89.10 | 0.417 [0.337, 0.508] | 0.681 |
| lowpass | 92.16 | 0.455 [0.390, 0.525] | 0.790 |

![Macro-F1 and S-class F1 by variant](results/integration/integration_figure.png)

The changes below are averages over the patient resamples (report section 3.4), so they need not equal a subtraction of two numbers in the table.

- **No variant improved on the unfiltered signal** in the main comparison.
- **Supported:** bandpass lowered macro-F1 by 0.051 [95 % interval 0.004 to 0.081] and EMD by 0.046 [0.009 to 0.078]. Most of this is in the V class.
- **Suggestive:** the 0.5 Hz highpass lowered macro-F1 by 0.036, but its interval [-0.002 to 0.066] includes zero.
- **Not established:** any difference from wavelet or lowpass.
- With detected R-peaks the pattern is the same: macro-F1 0.454 (none), 0.413 (bandpass), 0.453 (wavelet), 0.405 (emd), 0.417 (highpass), 0.452 (lowpass).
- **Suggestive:** follow-up tests show most of the loss comes from removing the baseline level of each beat. Part of it is not explained.

**R-peak detector** (our Pan-Tompkins style code, test patients, no filtering): 218 of 49,712 beats missed and 208 false detections (99.56 % sensitivity, 99.58 % precision). We developed it while looking at all 44 records, so these figures are slightly optimistic.

**Tuned forest** (equal class priors): without filtering, macro-F1 is 0.467 and S sensitivity 8.3 %, but accuracy falls to 88.78 %.

- **Supported:** EMD lowered V-class F1 by 0.169 [0.025 to 0.282].
- **Suggestive:** bandpass (0.169) and highpass (0.158) lowered V-class F1 by a similar amount, but their intervals include zero.
- **Not established:** any change in macro-F1 for the tuned forest.

**The S class is almost not learned.** With true R-peaks and no filtering, S sensitivity is 2.4 % with the baseline forest (1.7 to 2.7 % across variants) and 8.3 % with the tuned one. One test patient (record 232) holds about three quarters of all S beats, so S scores say little about S beats in general.

## Extension: a small int8 neural network for hardware

This was added after the denoising study, to have a model small enough for hardware.

- Network: 63 inputs, 8 hidden units, 4 outputs. 536 weights, 12 biases, 536 multiply-accumulates per beat.
- Inputs: 2 RR features and 61 waveform samples. No denoising. No future beat is used.
- Same record split, true R-peaks, 49,661 test beats.
- We tried 3 feature sets with 2 class weightings and chose the exported model using DS1 only. Some of the other choices were clearly worse than the tuned forest (feature set 1 balanced in macro-F1 and V-class F1, feature set 3 balanced in V-class F1).

Exported model (seed 1):

- Float: macro-F1 0.459. Int8: macro-F1 0.463. They give the same class on 98.43 % of beats.
- Int8 recall: N 94.7 %, **S 4.6 %**, V 87.4 %, **F 11.9 %**.

Compared with the forests, using the average of 3 seeds (network macro-F1 0.477; the forests use different features):

These two are actual differences between the scores, not averages over resamples:

- Network minus baseline forest: +0.024 [-0.034, +0.062].
- Network minus tuned forest: +0.010 [-0.033, +0.048].
- **Not established:** that the network is better than either forest. S and F beats are mostly missed.

**It is sensitive to R-peak position.** We moved the R-peak position on the test beats and ran the int8 model again. The shift is in samples at 360 Hz (1 sample is about 2.8 ms, 5 samples about 14 ms). Only the waveform window and its baseline move; the RR features stay the same.

| Shift (samples) | Macro-F1 | N % | S % | V % | F % |
|---|---|---|---|---|---|
| -5 | 0.274 | 55.2 | 3.7 | 67.1 | 78.9 |
| -3 | 0.385 | 71.3 | 9.4 | 71.2 | 74.5 |
| -1 | 0.462 | 88.0 | 7.6 | 85.0 | 43.6 |
| 0 | 0.463 | 94.7 | 4.6 | 87.4 | 11.9 |
| +1 | 0.449 | 97.7 | 2.7 | 87.5 | 1.3 |
| +3 | 0.367 | 89.0 | 3.3 | 90.1 | 0.0 |
| +5 | 0.314 | 75.0 | 6.8 | 90.7 | 0.0 |

We did not study why. This means the results with true R-peaks may not hold with a real detector.

Weights, test vectors and the hardware description are in `results/mlp_hw/export/real/` (see `MODEL_SPEC_FOR_HARDWARE.md`). **The test vectors are made from MIT-BIH data.**

## Limitations and what we did not test

- Only 22 test patients, so intervals are wide. With many comparisons, one "clear" result can be chance.
- One database, one lead (MLII), one split.
- Records 201 (training) and 202 (test) come from the same person, so the split is not fully patient-independent. We did not test how much this affects the results.
- The network was not tested with detected R-peaks.
- No Verilog, no FPGA board, no live ECG.
- No test with artificially added noise. No comparison with classical classifiers other than Random Forest.
- Two runs with the same settings gave 0.457 and 0.453 for the unfiltered signal. The cause is unknown, so differences of about 0.01 should not be interpreted.

## Where to find things

- Full report: `docs/ECG_Denoising_Report.docx`. Slides: `docs/ECG_Denoising_Slides.pptx`.
- Main denoising results: `results/integration/`
- Tuned forest: `results/integration_tuned/`
- Follow-up tests: `results/integration_beatnorm/`, `results/integration_hpsweep/`
- Network results: `results/mlp_hw/mlp/real/` and `results/mlp_hw/mlp/jitter_real.csv`
- Code: `src/` (filters and detector in `src/track_a_signal/`, network in `src/mlp_hw/`)
- Record split: `data/splits/ds1_ds2_split.json`

## Software

MATLAB R2026a. Toolboxes: Signal Processing, Wavelet, and Statistics and Machine Learning.

**Caution:** `run_integration.m` writes into the `results/` folder and can overwrite the saved results.

## Data and credit

This project uses the **MIT-BIH Arrhythmia Database** from **PhysioNet**, available under the Open Data Commons Attribution License v1.0. The files in `data/raw/` come from that database.

- G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Engineering in Medicine and Biology Magazine, 20(3):45-50, 2001.
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, 101(23):e215-e220, 2000.

## Licence

Our own code and documents are under the MIT License (see `LICENSE`). It does not cover the MIT-BIH data or files made from it, including the `results/` folder (except the hardware specification document).