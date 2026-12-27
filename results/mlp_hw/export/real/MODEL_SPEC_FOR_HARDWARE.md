# MODEL SPEC FOR HARDWARE: set 2, empirical, seed 1

Layers: 63 inputs -> 8 hidden (ReLU) -> 4 outputs. 536 weights (int8), 12 biases (int32), 536 multiply-adds per beat.
Classes: 0=N, 1=S, 2=V, 3=F. 360 samples per second. R = sample index of the R-peak. a[n] = raw ADC value, MLII.

## Inputs, in this order
- x0 = RR_prev = R(this beat) - R(previous beat), in samples.
- x1 = RR_local_avg8 = mean of the last up to 8 RR intervals, including RR_prev.
- x2..x62 = waveform at offsets -30..+30 from R (61 samples).
- Baseline: B16 = sum of a[R-90 .. R-75] (16 samples). Mean = B16/16. Do not round it: use d = 16*a[R+o] - B16.
- Units: mV = d / (16*200). Gain 200 ADC per mV is from the header of record 100; other records not checked. The ADC zero (1024) cancels.

## First beats of a record
- Beat 1 (no previous R): no classification.
- Beats 2 to 8 (k = 1 to 7 intervals): average the k available intervals, as in training.
- Keep the 8 intervals uncapped in the buffer (16 bits each). Cap only the value used as input.

## Cap on timing inputs
2 s = 720 samples. x0: n = min(RR_prev, 720). x1: S = min(sum of k intervals, 720*k).

## int8 conversion (round half up, saturate to -127..+127); >> is arithmetic shift
- x0 (e=5): y = n*32 + 180;   q = ((y>>3) * M1) >> 23
- x1 (e=6): y = S*64 + 180*k; q = ((y>>3) * Mk) >> 23
- M1..M8 = 186414, 93207, 62138, 46604, 37283, 31069, 26631, 23302
  (M1 needs 18 bits unsigned: check it fits your multiplier.)
- Waveform: y = (d << e) + 1600;  m = y >> 7;  q = (((m + 25600) * 41944) >> 20) - 1024
- e by offset: -30..-19: 6 | -18..-10: 5 | -9..-4: 4 | -3..+4: 3 | +5..+23: 4 | +24..+30: 5
These formulas equal floor(value * 2^e + 0.5) before saturation (checked over all 11-bit ADC differences and capped RR values).

## Network
- Hidden unit j: acc = b1[j] + sum over i of w1[j][i]*q[i]
  h[j] = (acc + 32) >> 6, then min(max(h, 0), 127)
- Output c: out[c] = b2[c] + sum over j of w2[c][j]*h[j]   (no shift)
- Class = largest out[c]; on a tie the LOWEST index wins (replace only if strictly greater).

## Scales (value = integer * 2^-exponent)
| | input | weights | bias / accumulator | right shift | output |
|---|---|---|---|---|---|
| layer 1 | 3 (after per-input scaling) | 6 | 9 | 6 | 3 |
| layer 2 | 3 | 5 | 8 | none | 8 |

The per-input e values above already include the training standardisation. The mean is inside the bias.

## Accumulator
Use int32. On DS2 the largest value seen was 15005 and the largest partial-sum bound 65297. int16 is not safe.

## Files (results/mlp_hw/export/real)
w_layer1.hex (8 rows x 63, unit by unit), w_layer2.hex (4 x 8), b_layer1.hex, b_layer2.hex, input_shift.hex, tv_inputs_int8.hex, tv_outputs_int32.hex, tv_class.hex, model_info.txt. Two's complement, one value per line.

## Timing
The last sample needed is R+30 (83 ms after R). The sample buffer must hold at least R-90..R+30 (121 samples), plus the detector's delay.

## Not tested
- The integer input formulas against the MATLAB feature files (the test vectors start at int8).
- Detected R-peaks: the model was trained and tested with annotated peaks.
- Any Verilog or board. Performance: on DS2 the model agrees with float on 98.4 % of beats; int8 macro-F1 0.463; S and F beats are mostly missed.
