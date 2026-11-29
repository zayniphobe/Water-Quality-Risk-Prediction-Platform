# Water chemistry dataset

Source: Aditya Kadiwal, Water Quality, Kaggle
(https://www.kaggle.com/datasets/adityakadiwal/water-potability).
The publisher lists the dataset as CC0. The original CSV has 3,276 samples and
nine measurements. The label `Potability` is 0 for unsuitable and 1 for potable.
The model uses the unsuitable class as its positive class.

| Measurement | Description and unit |
| --- | --- |
| ph | acidity on a scale from 0 to 14 |
| Hardness | hardness in mg/L |
| Solids | total dissolved solids in ppm |
| Chloramines | chloramines in ppm |
| Sulfate | sulfate in mg/L |
| Conductivity | conductivity in µS/cm |
| Organic_carbon | organic carbon in ppm |
| Trihalomethanes | trihalomethanes in µg/L |
| Turbidity | turbidity in NTU |

All nine features are stored as floating point numbers. The data owner is
Zayan Mehmood (23L-2628), Member 1. The dataset has no sample identifier or sampling time. We hash the
measurement tuple for a stable entity key and use a fixed reference date for
the demonstration. It does not represent when the water was collected.
We test retrieval one second after the snapshot with a one day freshness
limit. Live retrieval by sample ID would require genuine collection timestamps.
New samples can be scored with the nine measurements in the request.

The source has gaps in pH, sulfate and trihalomethanes. Validation allows
up to 30 percent missing in those columns. The model learns medians only from
training data and applies those medians at inference. Other columns must be
present. Feast stores the unfilled measurements in Parquet and SQLite, so both
retrieval paths use the same fitted preprocessing. A production feature store
would use durable shared offline storage and a shared online store.
