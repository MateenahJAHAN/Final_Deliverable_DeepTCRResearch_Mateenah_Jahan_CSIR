# January traineeship code and setup

This checkout focuses on the January 2026 research record. The [January report](paper/main.pdf), original data artifacts and model checkpoints are preserved. Its reported AUROC of 0.754 is exploratory sequence-level performance, not validation in unseen patients.

## Historical environment

The original requirements specify Python 3.10, TensorFlow/Keras 2.12 and DeepTCR 2.1.29. The recorded training used an H100 GPU. Large files may require Git LFS. Use only data you are authorized to access; the source cohort is [GSE241783](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE241783).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The data preparation scripts are in `scripts/01_environment_setup.py` through `scripts/05_deeptcr_setup.py`. Script 06 records the original sequence-model training design. Its split is by records rather than patients, and its saved source and logs do not fully recover the historical execution configuration. A new run is not guaranteed to reproduce the report's number. It cannot establish generalization to new patients.

Scripts 07–13 and the old figure generator are disabled because they can substitute random scores, treat epochs as folds, or draw simulated performance/attention figures. Their unmodified historical versions remain in the [January snapshot](https://github.com/MateenahJAHAN/Final_Deliverable_DeepTCRResearch_Mateenah_Jahan_CSIR/tree/795920ed2caeeef82f5fc4000c2912a6cb82ff99/scripts). The saved artifact descriptions explain which results can be read as historical records. Scripts 14–15 retain their corrected PCA/K-means descriptions; these analyses must not be presented as a trained variational autoencoder.

No model was trained as part of this repository reorganization. It restores the scope and provenance of the traineeship, not a newly validated experiment.

## Separate patient-held-out follow-up

The complete later study and its executable instructions are retained at the [follow-up revision](https://github.com/MateenahJAHAN/Final_Deliverable_DeepTCRResearch_Mateenah_Jahan_CSIR/tree/8e7903997de2c015feef20ddb76434bcfae7b442). Follow its `SETUP.md` to reproduce the patient-held-out analysis, rather than interpreting the January score as that result.
