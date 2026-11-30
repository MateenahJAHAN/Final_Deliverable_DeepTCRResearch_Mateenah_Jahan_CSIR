# T-cell receptor analysis during the CSIR–IGIB traineeship

Mateenah Jahan · Research training with Dr. Sherry Bhalla · August 2025–January 2026

This project used DeepTCR to explore T-cell receptor repertoires and response to CD19 CAR-T therapy in 34 patients with B-cell lymphoma. I prepared 239,637 paired-TCR records and worked on data processing, model training and repertoire analysis. I also helped update DeepTCR for Python 3.10 and TensorFlow 2.12, acknowledged in [release 2.1.28](https://pypi.org/project/DeepTCR/2.1.28/).

**[January 11 traineeship report (PDF)](paper/main.pdf) · [Original January source snapshot](https://github.com/MateenahJAHAN/Final_Deliverable_DeepTCRResearch_Mateenah_Jahan_CSIR/tree/795920ed2caeeef82f5fc4000c2912a6cb82ff99) · [Code and setup](SETUP.md)**

## The January result

The traineeship report recorded **AUROC 0.754 for the exploratory sequence-level analysis**. This is the originally reported score, not an estimate of prediction in unseen patients. The original split placed records from the same patients in training and testing; the values averaged for the reported score include repeated test epochs.

The report and its figures are retained as historical research material. The saved attention rankings came from a random fallback, and the historical ROC and training-curve panels include simulated values. They are not evidence for predictive TCR motifs or independent patient validation. [Figure provenance](figures/paper_final/README.md)

## Files

| Material | Location |
| --- | --- |
| January report, source and references | [paper/](paper/) |
| Data preparation and original sequence-model code | [scripts/](scripts/README.md) |
| Original recorded tables and model outputs | [results/](results/README.md) |
| Cohort and analysis figures | [figures/paper_final/](figures/paper_final/README.md) |
| Original model checkpoints and training logs | `DeepTCR_MonteCarlo_100folds_*` and `logs/` |

The subsequent patient-held-out study is a separate [follow-up record](https://github.com/MateenahJAHAN/Final_Deliverable_DeepTCRResearch_Mateenah_Jahan_CSIR/tree/8e7903997de2c015feef20ddb76434bcfae7b442), with its own results, controls, paper and reproduction instructions. The current page describes the traineeship; it does not replace that evidence or recast its conclusions.

[DeepTCR framework paper](https://doi.org/10.1038/s41467-021-21879-w) · [Source cohort](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE241783)
