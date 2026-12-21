"""Each live session owns one CSV; commit each accepted repetition atomically."""

import csv
import os
from pathlib import Path
import tempfile

from .features import FEATURE_COLUMNS, validate_seconds

COLUMNS = ("subject", "sessionIndex", "rep", *FEATURE_COLUMNS)
REPETITIONS = 20
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "volunteers"


class Session:
    def __init__(self, number: int, directory: Path = DATA_DIR):
        if number not in range(1, 6):
            raise ValueError("Номер участника должен быть от 1 до 5.")
        self.subject = f"v{number:03}"
        directory.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.subject}-"
        indices = [p.stem[len(prefix):] for p in directory.glob(f"{prefix}*.csv")]
        self.index = 1 + max((int(i) for i in indices if i.isascii() and i.isdigit()), default=0)
        while True:
            self.path = directory / f"{prefix}{self.index:03}.csv"
            try:
                stream = self.path.open("x", encoding="utf-8", newline="")
            except FileExistsError:
                self.index += 1
                continue
            with stream:
                csv.writer(stream).writerow(COLUMNS)
            break
        self.count = 0

    def save(self, rep: int, seconds: tuple[float, ...]):
        if rep != self.count + 1 or rep > REPETITIONS:
            raise ValueError("Повторный или недопустимый номер попытки.")
        validate_seconds(seconds)
        # A session contains at most 20 rows; replace the complete snapshot so
        # interruption during a write cannot truncate an earlier repetition.
        with self.path.open(encoding="utf-8", newline="") as src:
            rows = list(csv.reader(src))
        if not rows or tuple(rows[0]) != COLUMNS or len(rows) != rep:
            raise ValueError("CSV сеанса изменился во время сбора.")
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                          dir=self.path.parent, delete=False)
        try:
            with tmp:
                writer = csv.writer(tmp)
                writer.writerows(rows)
                writer.writerow((self.subject, self.index, rep, *seconds))
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        self.count = rep
