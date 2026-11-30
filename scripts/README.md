# Traineeship analysis code

Scripts 01–06 record data preparation and the original sequence-model training workflow. The training split is record-based and the report's 0.754 is an exploratory historical score.

The post-training and performance/attention generators (07–13 and `generate_modern_figures.py`) are disabled: the saved artifacts include epoch summaries, simulated curves and random fallback weights. The complete original code remains available in the [January snapshot](https://github.com/MateenahJAHAN/Final_Deliverable_DeepTCRResearch_Mateenah_Jahan_CSIR/tree/795920ed2caeeef82f5fc4000c2912a6cb82ff99/scripts).

Scripts 14–15 describe PCA/K-means repertoire summaries, with t-SNE or UMAP visualization; they do not establish VAE-derived cell states or clinical prediction. See [setup](../SETUP.md) and [artifact provenance](../figures/paper_final/README.md).
