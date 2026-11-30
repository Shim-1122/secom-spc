"""Load runs.csv into SQLite and execute sql/secom_queries.sql, printing each result."""
import csv, sqlite3, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
con = sqlite3.connect(":memory:")
con.create_function("SQRT", 1, lambda x: None if x is None else x ** 0.5)
with open(root / "reports/exports/runs.csv", newline="") as f:
    r = csv.DictReader(f)
    cols = r.fieldnames
    con.execute(f'CREATE TABLE runs ({", ".join(f"{c}" for c in cols)})')
    rows = [[(int(v) if c == "fail" else v) for c, v in row.items()] for row in r]
    con.executemany(f'INSERT INTO runs VALUES ({",".join("?" * len(cols))})', rows)
sql = (root / "sql/secom_queries.sql").read_text()
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 12
for stmt in [s.strip() for s in sql.split(";") if "SELECT" in s.upper()]:
    cur = con.execute(stmt)
    print("\n" + stmt.splitlines()[0] if stmt.startswith("--") else "")
    print([d[0] for d in cur.description])
    for i, row in enumerate(cur):
        if i < limit: print(row)
