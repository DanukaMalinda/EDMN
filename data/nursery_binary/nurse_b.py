from data.nursery_binary import prep
import numpy as np

def load_data():
    dataset = prep.prep_data()
    print(dataset.head())

    # dataset
    X_n = dataset.drop(columns=['att9']).values.astype(np.float32)
    y_n = dataset['att9'].values.astype(np.int64)

    return X_n, y_n