"""对开发机快照逐文件核验，只读。"""

import csv
import hashlib
import sys
from pathlib import Path

directory = Path(__file__).resolve().parents[1] / "provenance"
failed = 0


def records():
    for filename in ["files.csv", "ik_files.csv", "bone_ik_files.csv"]:
        with (directory / filename).open(encoding="utf-8") as f:
            yield from csv.DictReader(f)


for count, row in enumerate(records(), start=1):
    path = Path(row["absolute_path"])
    try:
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if path.stat().st_size == int(row["bytes"]) and digest == row["sha256"]:
            continue
        print("文件已变化", path)
    except OSError as error:
        print(error)
    failed += 1
print(f"已检查 {count} 个文件，异常 {failed} 个")
sys.exit(int(failed > 0))
