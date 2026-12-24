# Stage 5: why do filters that remove slow content lower V-class F1?

All numbers below are copied from the three result blocks of `run_integration.m`
(baseline Random Forest: 100 trees, empirical prior, leaf 1; ground-truth peaks; 3 forest seeds;
DS1 train / DS2 test; paired patient-level bootstrap, 2,000 resamples of the 22 DS2 patients).
"Change" is the paired difference against `none` within the same run; the interval is the
95 % bootstrap interval; "excl. 0" means the interval does not contain zero.

## The question
In Stage 4, every filter that removes content below 0.5 Hz (bandpass, highpass, EMD) lowered
macro-F1, mostly through the V class; wavelet and the 40 Hz low-pass did not. Two explanations
fit that result and were not separated:
- **H1** the forest uses each beat's baseline level (the absolute signal level that raw
  amplitude features contain), so removing slow content removes information;
- **H2** a sharp 0.5 Hz high-pass distorts the slow parts of wide beats, changing the shape
  the forest relies on.

## Results

**A. Stage 4, raw amplitude features** (macro-F1 / V-class F1)
| Variant | macro-F1 / V-F1 | Change in macro-F1 [interval] | Change in V-F1 [interval] |
|---|---|---|---|
| none | 0.457 / 0.794 | | |
| bandpass | 0.400 / 0.613 | -0.051 [-0.081, -0.004] excl. 0 | -0.165 [-0.247, -0.025] excl. 0 |
| emd | 0.407 / 0.651 | -0.046 [-0.078, -0.009] excl. 0 | -0.129 [-0.193, -0.020] excl. 0 |
| highpass 0.5 Hz | 0.417 / 0.681 | -0.036 [-0.066, +0.002] | -0.096 [-0.177, +0.018] |
| wavelet | 0.454 / 0.783 | -0.003 [-0.010, +0.005] | -0.009 [-0.031, +0.015] |
| lowpass 40 Hz | 0.455 / 0.790 | -0.001 [-0.008, +0.004] | -0.005 [-0.018, +0.002] |

**B. `beatnorm`: each beat's own baseline (median of its first 18 samples) subtracted**
| Variant | macro-F1 / V-F1 | Change in macro-F1 [interval] | Change in V-F1 [interval] |
|---|---|---|---|
| none | 0.453 / 0.767 | | |
| bandpass | 0.425 / 0.683 | -0.026 [-0.043, -0.004] excl. 0 | -0.074 [-0.132, +0.001] |
| emd | 0.440 / 0.745 | -0.015 [-0.034, -0.003] excl. 0 | -0.020 [-0.041, -0.002] excl. 0 |
| highpass 0.5 Hz | 0.438 / 0.722 | -0.013 [-0.025, +0.000] | -0.040 [-0.079, +0.006] |
| wavelet | 0.447 / 0.747 | -0.004 [-0.015, +0.024] | -0.017 [-0.030, +0.001] |
| lowpass 40 Hz | 0.435 / 0.707 | -0.015 [-0.031, +0.006] | -0.053 [-0.090, -0.003] excl. 0 |

**C. `hpsweep`: high-pass only, cutoff varied (raw amplitude features)**
| Cutoff | macro-F1 / V-F1 | Change in macro-F1 [interval] | Change in V-F1 [interval] |
|---|---|---|---|
| none | 0.453 / 0.788 | | |
| 0.05 Hz | 0.429 / 0.699 | -0.022 [-0.042, +0.001] | -0.081 [-0.136, -0.005] excl. 0 |
| 0.10 Hz | 0.431 / 0.711 | -0.019 [-0.038, +0.003] | -0.066 [-0.118, +0.008] |
| 0.25 Hz | 0.423 / 0.690 | -0.026 [-0.044, -0.000] excl. 0 | -0.088 [-0.140, -0.002] excl. 0 |
| 0.50 Hz | 0.417 / 0.681 | -0.033 [-0.059, +0.002] | -0.092 [-0.160, +0.010] |

The 0.5 Hz row of C (-0.033 / -0.092) replicates the highpass row of A (-0.036 / -0.096), which
is a useful consistency check. The `none` rows differ slightly between runs (see caveats).

## Decision rules applied
- `beatnorm`: the macro-F1 loss shrinks from -0.051 to -0.026 (bandpass), -0.046 to -0.015
  (EMD) and -0.036 to -0.013 (highpass), i.e. by roughly half to two thirds, but bandpass and
  EMD stay clearly below `none`. That is the "in between" outcome: **partly H1**.
- `hpsweep`: most of the loss is already present at 0.05 Hz (V-F1 -0.081 of the -0.092 seen at
  0.5 Hz; macro-F1 -0.022 of -0.033). The remaining growth with cutoff is small and the
  intervals overlap heavily, so no dose-response can be claimed. A 0.05 Hz high-pass mainly
  removes the DC level and very slow drift, so this pattern **favours H1** over H2.
- Both experiments point the same way, so the main finding is supported at the level below.

## What we can claim
1. No denoising variant improved classification in any setup tested.
2. With raw amplitude features, removing very slow content (even below 0.05 Hz) lowers
   V-class F1 by about 0.07-0.09 and macro-F1 by about 0.02-0.03.
3. Most of that loss is explained by the loss of the absolute baseline level, which raw
   amplitude features contain: subtracting each beat's own baseline removes half to two thirds
   of it, and a very gentle high-pass already causes most of it.
4. Wavelet denoising and a 40 Hz low-pass do not change the result with raw features.
5. R-peak detection is not affected by the denoising choice (Stage 4).

## What we cannot claim
- **A mechanism for the remainder.** Bandpass and EMD still lower macro-F1 after beat
  normalisation. Filter distortion of the beat shape (H2) is possible for that remainder but
  was not shown.
- **Why the absolute level helps.** One possible reading is that it carries recording-specific
  information rather than heartbeat shape, which would make the `none` score partly a shortcut.
  This is a hypothesis; nothing here tests it.
- **Generality.** Only one feature set (raw amplitude windows) and one classifier (baseline
  Random Forest) were used.
- **Anything about the S class.** S sensitivity stays between 2 % and 5 % in every run; none
  of the S-class differences is meaningful.
- **That under `beatnorm` the 40 Hz low-pass hurts.** It appears (V-F1 -0.053) but it is one
  of many comparisons; a guess that fast detail matters once the baseline is gone is untested.

## Caveats
- 22 test patients: the intervals are wide (absolute macro-F1 intervals span about 0.15), and
  each table has 10-12 paired comparisons, so an isolated "excl. 0" can be chance. Direction
  that is consistent across several rows is more trustworthy than any single interval.
- The `none` reference differs a little between the two raw-feature runs (macro-F1 0.457 vs
  0.453, V-F1 0.794 vs 0.788) although settings and seeds were the same. The training matrices
  of the two runs were compared and are identical (same size, maximum difference 0), so the
  cause is not known: the test matrices and labels have not been compared, and run-to-run
  variation in forest training is another possibility. Differences of about 0.005 in
  macro-F1 should therefore not be interpreted. Compare variants only within one run, as the
  paired tables do.
- `beatnorm` changed `none` itself (V-F1 0.794 to 0.767) and roughly doubled its S-class F1
  (0.046 to 0.081). Those cross-run differences were not tested formally.

## Status
Stage 5 is complete with a partial, evidence-based answer. The remaining open items are the
S-class pass with a tuned model (Stage 6), the classifier comparison (Stage 7) and the writeup.
