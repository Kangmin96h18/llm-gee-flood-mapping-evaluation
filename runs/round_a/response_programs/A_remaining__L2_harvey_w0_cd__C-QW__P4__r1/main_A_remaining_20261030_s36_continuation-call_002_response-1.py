
import json, math

class CDResult(dict):
    __slots__ = ()
    def __init__(self, status, mean, std, threshold):
        super().__init__(status=status, mean=mean, std=std, threshold=threshold)
    def __getitem__(self, key):
        if isinstance(key, int):
            return (self["status"], self["mean"], self["std"], self["threshold"])[key]
        return dict.__getitem__(self, key)
    def __iter__(self):
        return iter((self["status"], self["mean"], self["std"], self["threshold"]))
    def __eq__(self, other):
        if isinstance(other, (tuple, list)):
            return tuple(self) == tuple(other)
        return dict.__eq__(self, other)

r = CDResult("OK", 1.0, 2.0, -1.0)
print("dumps:", json.dumps(r))
print("dumps nested:", json.dumps({"a": r, "n": 3}))
a, b, c, d = r
print("unpack:", a, b, c, d)
print("getitem int:", r[0], r[3])
print("getitem str:", r["status"])
print("eq dict:", r == {"status": "OK", "mean": 1.0, "std": 2.0, "threshold": -1.0})
print("eq tuple:", r == ("OK", 1.0, 2.0, -1.0))
print("keys:", list(r.keys()), "items:", list(r.items()))
print("dict(r):", dict(r))
print("isinstance dict:", isinstance(r, dict))
print("copy:", json.dumps({**r}))
