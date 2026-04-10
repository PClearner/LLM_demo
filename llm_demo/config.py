import json
from dataclasses import dataclass, asdict


class Config:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            self._data = json.load(f)

    def __getattr__(self, key):
        # 用 config.lr 的方式访问，自动去字典里找
        if key.startswith("_"):
            raise AttributeError(key)
        return self._data[key]

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=4, ensure_ascii=False)
