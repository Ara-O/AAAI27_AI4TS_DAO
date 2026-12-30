import os
import h5py
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
import multiprocessing as mp

import sys

sys.path.append("../")
from data.utils.denoise import denoise

def load_sph_dataset(DATA_PATH):
    metadata = pd.read_csv(os.path.join(DATA_PATH, "metadata.csv"))
    codes = pd.read_csv(os.path.join(DATA_PATH, "code.csv"))
    
    code_mappings = codes[['Code', 'Category']]
    code_mappings = {str(key): value for (_, (key, value)) in code_mappings.iterrows()}
    
    def single_category(aha_code):
        cats = {code_mappings.get(s.split("+")[0]) for s in str(aha_code).split(";")}
        if None in cats or len(cats) != 1:
            return None
        return cats.pop()

    # Keep only single label instances
    metadata['AHA_Code_Mapped'] = metadata['AHA_Code'].apply(single_category)
    metadata = metadata.dropna(subset=['AHA_Code_Mapped']).reset_index(drop=True)

    # create label -> index mapping
    unique_labels = sorted(metadata['AHA_Code_Mapped'].dropna().unique())
    label2idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    
    num_classes = len(unique_labels)
    print("num_classes:", num_classes, "labels:", unique_labels)

    data_list = [] 

    def process_row(row):
        import warnings
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        
        ecg_data_path = os.path.join(DATA_PATH, "records", row.ECG_ID + ".h5")
        
        if not os.path.exists(ecg_data_path):
            return None
        try:
            with h5py.File(ecg_data_path, 'r') as f:
                ecg = np.array(f['ecg']) 
        except Exception as e:
            print("error reading", ecg_data_path, e)
            return None

        label = row.AHA_Code_Mapped

        ecg = np.array([denoise(lead) for lead in ecg])
        
        if pd.isna(label) or (label not in label2idx):
            return None

        return (ecg, label2idx[label]), row.Patient_ID
     
    # Use all physical cores by default
    n_jobs = max(1, min(mp.cpu_count() - 1, 60))  # Windows caps process pools at ~61

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=10
    )(
        delayed(process_row)(row)
        for row in metadata.itertuples(index=False)
    )
    
    results = [r for r in results if r is not None]
    data_list = [r[0] for r in results]
    patient_ids = [r[1] for r in results]

    return data_list, patient_ids, num_classes, label2idx


