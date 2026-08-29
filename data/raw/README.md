# Raw Data

This directory is reserved for the original IJCAI-18 Alimama training data.

Expected raw file:

```text
ijcai_round2_train.txt
```

The raw dataset is not included in this repository because of its large file size.

To run the project locally, place the original training file at:

```text
data/raw/ijcai_round2_train.txt
```

Then run:

```text
notebooks/00-data-preparation.ipynb
```

The data preparation notebook reads the original TXT file in chunks, validates the schema and labels, and converts it into the Parquet dataset used by the downstream notebooks.