from dataclasses import dataclass
from pathlib import Path
import pandas as pd 
from typing import Optional, List

@dataclass
class IngestFile():
    path: str
    file_type: str
    total_rows: int
    total_cols: int
    columns: list[str]
    sample_rows: int


def read_dataset(file_path: str, sample_rows: int) -> IngestFile:
    # Dummy implementation for illustration purposes
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    suffix = path.suffix.lower()
    if suffix == ".csv":
        file_type = "csv"
        content = pd.read_csv(file_path)


    elif suffix == ".xlsx":
        file_type = "xlsx"
        content = pd.read_excel(file_path)

    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    
    num_rows, num_cols = content.shape
    df_sample = content.head(min(sample_rows, num_rows)).copy()
    meta =  IngestFile(
        path=file_path,
        file_type=file_type,
        total_rows=num_rows,
        total_cols=num_cols,
        columns=content.columns.tolist(),
        sample_rows=5
    )

    return content, df_sample, meta
