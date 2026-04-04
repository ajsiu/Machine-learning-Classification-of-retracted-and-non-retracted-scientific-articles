
import pandas as pd
from datasets import DatasetDict, Dataset

def dataSetSplit(df, frac=0.2):
    test_df = df.sample(frac=frac) #fails here
    s = set(list(test_df['doi']))
    train_df = df[ ~df['doi'].isin(s) ]
    return train_df, test_df


train_dataset = pd.read_csv("llm_trainingSet.csv", header=0)

train_df, val_df = dataSetSplit(train_dataset, 0.2)

dataset_train = Dataset.from_pandas(train_df)
dataset_val = Dataset.from_pandas(val_df)

test_set = pd.read_csv("llm_validationSet.csv", header=0) #validation

dataset_test = Dataset.from_pandas(test_set)

dataset = DatasetDict({
    'train': dataset_train,
    'val': dataset_val,
    'test': dataset_test
})

save_path = './llm_data'

dataset.save_to_disk(save_path)
