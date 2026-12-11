import json


def commit_json(path, value):
    pending=path.with_suffix(path.suffix+".tmp")
    pending.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    pending.replace(path)
