"""Reading of the raw train set for training: CSV → parquet conversion, then column-wise reads.

Role: the train CSV is 1.9 GB; it is converted once to parquet (streamed by blocks, bounded memory), then only
the useful columns are read again (fast, low memory, suited to Colab).
Enforced types: id int64, text / date / source as strings, every variable as float32.
"""
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import DATE_COL, ID_COL, META_COLS, SOURCE_COL, TEXT_COL


class DataLoader:
    """Access to the train set: convert() once, then read(columns) and features()."""

    def __init__(self, csv_path: Path, parquet_path: Path):
        """Parameters: csv_path (x_train_final.csv), parquet_path (parquet copy created by convert)."""
        self.csv_path, self.parquet_path = Path(csv_path), Path(parquet_path)

    def column_types(self) -> dict[str, pa.DataType]:
        """Arrow types enforced from the CSV header (explicit metadata, everything else float32)."""
        with open(self.csv_path, "r", encoding="utf-8") as f:
            columns = f.readline().rstrip("\n").rstrip("\r").split(",")
        types = {ID_COL: pa.int64(), TEXT_COL: pa.string(), DATE_COL: pa.string(), SOURCE_COL: pa.string()}
        return {c: types.get(c, pa.float32()) for c in columns}

    def convert(self, block_size: int = 64 << 20, log=print) -> dict:
        """Converts the CSV to parquet block by block; returns a report (rows, seconds, size in MB)."""
        t0 = time.time()
        reader = pacsv.open_csv(
            self.csv_path,
            read_options=pacsv.ReadOptions(block_size=block_size, use_threads=True),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),      # speeches spanning several lines
            # empty text read as "", never as missing
            convert_options=pacsv.ConvertOptions(column_types=self.column_types(), strings_can_be_null=False),
        )
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.parquet_path.with_suffix(".parquet.tmp")
        writer, n = None, 0
        for batch in reader:
            table = pa.Table.from_batches([batch])
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table, row_group_size=100_000)
            n += table.num_rows
        writer.close()
        tmp.replace(self.parquet_path)       # atomic rename: a parquet file that exists is complete
        res = {"rows": n, "seconds": round(time.time() - t0, 1), "size_mb": round(self.parquet_path.stat().st_size / 2 ** 20, 1)}
        log(f"[data] {self.csv_path.name} → parquet: {res}")
        return res

    def read(self, columns: list[str] | None = None):
        """pandas DataFrame of the requested columns (all if None)."""
        return pq.read_table(self.parquet_path, columns=columns).to_pandas()

    def features(self) -> list[str]:
        """Names of the provided numeric variables (everything except id, clean_text, date, source)."""
        return [c for c in pq.read_schema(self.parquet_path).names if c not in META_COLS]
