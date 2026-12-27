# Development log

Authors: Ankit Navnath Gaikwad and Maitreya Chitnis.

The dates below are the commit dates in the Git history. A commit date shows when something was saved to the repository, not necessarily when the work was first done. Maitreya's commits appear under the names `MortalFox08` and `MaitreyaChitnis`.

## October 2026: the denoising study

**2 Oct**
- Added the MIT-BIH data, the DS1/DS2 split file and the data manifest (`6277446`).

**6 Oct**
- Replaced the WFDB Toolbox with our own MATLAB file readers (`7b088a0`, `8818220`).

**8 Oct** (Maitreya)
- Feature extraction (`c964762`).
- DS1/DS2 split loader (`ae79b4b`). This commit also changed the annotation reader (sample numbers shifted by one), so earlier outputs had to be rerun.

**9 Oct**
- Pan-Tompkins R-peak detector, MLII lead selection by name, first denoising comparison (`17ae2f9`).
- Maitreya: baseline Random Forest, tuning of tree count and class weighting, feature importance (`5453379`, `71cac87`, `5025808`).

**10 Oct**
- Maitreya: confusion matrices and per-class error analysis (`c943378`), and a small fix (`e29e7ab`).
- Removed duplicate copies of shared functions and superseded results (`71cac72`).

**11 Oct**
- Added denoising diagnostics, noise-stress and classifier-comparison scripts (`6de441b`).

**12 Oct**
- Maitreya: Stage 6 work (`22a29cd`).
- Integration results with 3 seeds (`739ee94`, `a7377d5`).

**13 Oct**
- First draft of the Track A report (`2991bc7`).

## December 2026: cleanup, report and the MLP extension

**24 Dec**
- Updated `run_integration.m` (`5c3a0f2`).
- Corrected wording in the Stage 6 report and removed a local file path (`0e84511`).
- Removed an autosave file, old validation CSVs and obsolete scripts (`f8950ac`), and extended `.gitignore` (`34e91aa`).
- Added the high-pass sweep results (`f660562`). The result files are dated 13 Oct 2026; they were committed on this day.
- Added the Stage 5 report and literature survey (`3b9a9d1`). The citations in the survey have not been checked.
- Fixed the RR labels in the feature importance charts (`b690b36`).

**25 Dec**
- Added the project report, without roll numbers and CRNs (`87e4edb`).
- Added the slide deck, and stated in the report that the high-pass result is only suggestive (`6d92055`).

**27 Dec**
- Added the small int8 MLP for hardware, with scripts and results (`0f62540`).
- Updated the README (`8b627f4`).

## Things we tried, dropped or changed

- **Early pilot:** a first test used only the first 300 seconds of records. Its figures are not full-record performance and are not used.
- **EMD:** the first version removed a fixed number of components. It did poorly in a pilot detection run and was replaced by a frequency rule before any classification result was computed.
- **Noise-stress test:** a script was written, but the test is not part of the results.
- **Classifier comparison:** planned, but not part of the report.
- **`check_vs_friend.m`:** not used for any reported result.
- **MLP comparison file:** two mistakes were found and fixed before the MLP results were committed. Averages over resamples had been labelled as differences, and forest predictions of class Q had been counted as another class.

## Open points

- In the main run the unfiltered macro-F1 was 0.457, and in the high-pass sweep it was 0.453. The training matrices were verified to be identical. The cause of the difference is unknown, so differences of about 0.01 should not be interpreted.
- Records 201 (in DS1) and 202 (in DS2) come from the same person. The report and slides first described the split as fully across patients; this was corrected on 28 Dec.
- The citations in the literature survey have not been checked. In the report, the Pan-Tompkins, Breiman and Goldberger references have not been checked.
