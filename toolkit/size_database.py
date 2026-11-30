"""Dataset dimension cache. Keep Studio's on-disk format and signatures."""
import json
import os
import tempfile

SIZE_DB_VERSION = "0.1.2"


class SizeDatabase(dict):
    def __init__(self, rows=None):
        super().__init__(rows or {})
        self.dirty = self.get("__version__") != SIZE_DB_VERSION
        if self.dirty:
            self.clear()
            self["__version__"] = SIZE_DB_VERSION

    def __setitem__(self, key, value):
        old = self.get(key)
        # JSON turns tuples into lists; equivalent rows should not rewrite.
        if old != value and not (
            isinstance(old, (list, tuple)) and isinstance(value, (list, tuple))
            and tuple(old) == tuple(value)
        ):
            super().__setitem__(key, value)
            self.dirty = True

    @classmethod
    def load(cls, path):
        try:
            with open(path, encoding="utf-8") as file:
                rows = json.load(file)
            if isinstance(rows, dict):
                return cls(rows)
        except (OSError, ValueError):
            pass
        return cls()

    def save(self, path):
        if not self.dirty:
            return
        # A unique adjacent staging file makes publication atomic, including
        # concurrently started workers; no cache file or user media is deleted.
        fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".aitk_size.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(self, file)
            os.replace(temporary, path)
            self.dirty = False
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
