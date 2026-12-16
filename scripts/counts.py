"""Row counts of one batch in the warehouse: `make counts MONTH=2021-06`."""

import sys

from sqlalchemy import text

from courtcls.data import warehouse

month = sys.argv[1]
with warehouse.engine().connect() as con:
    for table in ("clean.cases", "features.case_features"):
        n = con.execute(text(f"SELECT count(*) FROM {table} WHERE batch_month = :m"),
                        {"m": month}).scalar_one()
        distinct = con.execute(text(f"SELECT count(DISTINCT doc_id) FROM {table} "
                                    "WHERE batch_month = :m"), {"m": month}).scalar_one()
        print(f"{table:24s} batch {month}: {n} rows, {distinct} distinct doc_id")
