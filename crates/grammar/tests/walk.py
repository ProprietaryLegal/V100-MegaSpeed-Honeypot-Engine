# SPDX-License-Identifier: Apache-2.0
"""Exercise Muse's whole vocabulary and judge the completed walks independently."""
import json
from pathlib import Path
import subprocess
import sys
from jsonschema import Draft202012Validator

def case(i):
    key = f"key{i}"
    props = {
        key: {"enum": ["🌍", "中文", "a\nb", f"x{i}", None]},
        "flag": {"type": "boolean"},
    }
    value = {key: props[key]["enum"][i % 5], "flag": i % 2 == 0}
    if i % 4 == 0:
        props[key] = {"type": "array", "minItems": 1, "maxItems": 3, "items": props[key]}
        value[key] = [value[key], None]
    elif i % 4 == 1:
        props[key] = {"type": "string", "pattern": "^[AZ][0-9]{1,3}$"}
        value[key] = f"A{i}"
    elif i % 4 == 2:
        props[key] = {"anyOf": [{"const": f"value{i}"}, {"type": "boolean"}]}
        value[key] = f"value{i}"
    elif i % 8 == 3:
        props[key] = {"$ref": "#/$defs/choice"}
        value[key] = {"ok": None}
    schema = {"type": "object", "properties": props, "required": [key],
              "additionalProperties": False, "$defs": {"choice": {"const": {"ok": None}}}}
    if i % 3 == 0:
        schema["required"].append("flag")
    good = json.dumps(value, ensure_ascii=i%2 == 0, sort_keys=i%3 == 0, indent=2 if i%7 == 0 else None)
    bad = json.dumps({**value, key: [] if i%4 != 0 else [False]})
    return schema, good, bad

def extra(i):
    key = f"field{i}"
    item, value = [
        ({"type": "integer", "minimum": 1, "maximum": 9}, 1 + i % 9),
        ({"type": "string", "minLength": 2, "maxLength": 6}, "🌍\\x"),
        ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, None),
        ({"$ref": "#/$defs/tree"}, [[[False]]]),
        ({"type": "number", "exclusiveMinimum": -1, "exclusiveMaximum": 1}, 0.125),
    ][i % 5]
    schema = {
        "type": "object",
        "allOf": [{"properties": {key: item}, "additionalProperties": False}, {"required": [key]}],
        "$defs": {"tree": {"anyOf": [{"type": "boolean"},
                                    {"type": "array", "items": {"$ref": "#/$defs/tree"},
                                     "minItems": 1, "maxItems": 1}]}},
    }
    return schema, json.dumps({key: value}), json.dumps({key: {}})


def main():
    binary, model = map(Path,sys.argv[1:])
    rows = [case(i) for i in range(1000)] + [extra(i) for i in range(100)]
    judges = []
    for schema, good, bad in rows:
        Draft202012Validator.check_schema(schema)
        judge = Draft202012Validator(schema)
        judges.append(judge)
        judge.validate(json.loads(good))
        assert not judge.is_valid(json.loads(bad))
    result = subprocess.run([binary, model, "walk"], input="".join(json.dumps(row)+"\n" for row in rows),
                            text=True, stdout=subprocess.PIPE, check=True)
    lines = result.stdout.split("\n")
    assert lines.pop() == ""
    for judge, line in zip(judges,lines,strict=True):
        judge.validate(json.loads(json.loads(line)))
    print(f"jsonschema accepted {len(lines)} walks and rejected all spoiled answers")

if __name__ == "__main__":
    main()
