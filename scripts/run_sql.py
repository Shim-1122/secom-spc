"""Load runs.csv into SQLite and run sql/secom_queries.sql, printing each result.

Usage: python scripts/run_sql.py [ROWS] [--db PATH]
--db writes the database to PATH (for example secom.db) so it can be opened with sqlite3.
"""

import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_runs(con: sqlite3.Connection) -> None:
    with open(ROOT / "reports/exports/runs.csv", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        con.execute(f"CREATE TABLE runs ({', '.join(cols)})")
        rows = [
            [int(v) if c == "fail" else v for c, v in row.items()] for row in reader
        ]
        placeholders = ",".join("?" * len(cols))
        con.executemany(f"INSERT INTO runs VALUES ({placeholders})", rows)


def main() -> None:
    args = sys.argv[1:]
    db = ":memory:"
    if "--db" in args:
        i = args.index("--db")
        db = args[i + 1]
        del args[i : i + 2]
        Path(db).unlink(missing_ok=True)
    limit = int(args[0]) if args else 12
    con = sqlite3.connect(db)
    con.create_function("SQRT", 1, lambda x: None if x is None else x**0.5)
    load_runs(con)
    sql = (ROOT / "sql/secom_queries.sql").read_text()
    for stmt in [s.strip() for s in sql.split(";") if "SELECT" in s.upper()]:
        cur = con.execute(stmt)
        title = next((ln for ln in stmt.splitlines() if ln.startswith("-- ")), "")
        print(f"\n{title}")
        print([d[0] for d in cur.description])
        for i, row in enumerate(cur):
            if i < limit:
                print(row)
    con.commit()
    con.close()


if __name__ == "__main__":
    main()
