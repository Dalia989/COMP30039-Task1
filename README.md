# Bank Marketing: Decision Tree vs K-Nearest Neighbour

Coursework 2, Task 1. Machine Intelligence Systems (COMP 30043.1),
Middle East College.

Predicting whether a bank client subscribes to a term deposit.
11,162 records, 16 features, dataset from Kaggle.

## Files

- `bank_marketing_dt_vs_knn.ipynb` - notebook with outputs
- `bank_dt_knn.py` - the same code as a script
- `bank.csv` - the dataset
- `Task1_Output.pdf` - the output
- `requirements.txt` - library versions

## Results

Same 2,233 test records for all four.

| Model | Accuracy |
| --- | --- |
| Decision Tree, defaults | 78.91% |
| KNN, k = 5 | 81.73% |
| KNN, cross validated | 82.62% |
| **Decision Tree, cross validated** | **83.52%** |

## Run

```
pip install -r requirements.txt
python bank_dt_knn.py
```

Keep `bank.csv` in the same folder.
