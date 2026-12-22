# Local dataset

Run `python -m fraud.data` from the project root. The downloader verifies the TensorFlow mirror of the [ULB / Worldline dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and never overwrites a different file. The [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) explains the mirror.

Alternatively, extract Kaggle's file to `data/creditcard.csv` and skip the downloader. The pipeline validates the schema and records a new SHA-256 digest. Keep the raw CSV out of Git and images. Observe the source's terms for use and redistribution.
