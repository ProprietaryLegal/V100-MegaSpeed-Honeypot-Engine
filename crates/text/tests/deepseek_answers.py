# SPDX-License-Identifier: Apache-2.0
"""Read the two upstream fixture tables without loading the GPU runtime."""
import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path

tests = Path(sys.argv[1]).parent / "tests/tool_parsers"
source = tests / "test_deepseek_dsml_shapes.py"
tree = ast.parse(source.read_text())
items = []
for node in tree.body:
    if isinstance(node, ast.Assign):
        name = ast.unparse(node.targets[0])
        if name == "REQUEST":
            tools = next(a.value for a in node.value.keywords if a.arg == "tools")
            node.value = tools
        if not name.startswith("TOKENIZER"):
            items.append(node)
        if name == "BROKEN":
            break
    if isinstance(node, ast.FunctionDef) and node.name in ("_tool", "invoke", "block", "value"):
        items.append(node)
    if isinstance(node, ast.ClassDef) and node.name == "Broken":
        items.append(node)
data = dict(dataclass=dataclass, json=json)
exec(compile(ast.Module(items, []), str(source), "exec"), data)
tools = {item["function"]["name"]: item["function"]["parameters"] or {} for item in data["REQUEST"]}
tools["get_weather"] = {}
print(json.dumps(tools))
for name, (s, calls, text, _) in data["PLAIN"].items():
    print(json.dumps([name, s, calls, text, True]))
for name, broken in data["BROKEN"].items():
    s = broken.before + broken.call + broken.after
    print(json.dumps([name, s, [], s, False]))
weather = ast.parse((tests / "test_deepseekv41_tool_parser.py").read_text())
s = next(ast.literal_eval(n.value) for n in weather.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "TEXT")
print(json.dumps(["weather", s, [["get_weather", {"city": "北京", "days": 2}]], "说明", True]))
cut = data["OPEN"] + "\n" + data["OPEN_READ"]
for end in ("", "\n"):
    print(json.dumps(["length after a complete parameter", cut + end, [], cut + end, False]))
for quote in ('"', "'", chr(96)):
    s = quote + data["block"](data["READ"]) + quote
    print(json.dumps(["quoted complete block", s, [data["READ_ARGS"]], quote * 2, True]))
s = data["block"](data["READ"])
print(json.dumps(["doubled opener", data["OPEN"] + s, [data["READ_ARGS"]], "", True]))

broken = data["BROKEN"]["words between the tags"]
inner = broken.call.removeprefix(data["OPEN"] + "\n") + broken.after.removesuffix(data["CLOSE"])
rest = "\n" + inner + data["READ"] + "\n" + data["CLOSE"]
s = data["OPEN"] + "\n" + data["READ"] + rest
print(json.dumps(["broken second call", s, [data["READ_ARGS"]], rest, True]))
invoke, value = data["invoke"], data["value"]
first = invoke("write", value("content", data["LONE_START"]), value("path", "/a"))
rest = "\n<" + data["D"] + " invoke na"
s = data["OPEN"] + "\n" + first + rest
args = {"content": data["LONE_START"], "path": "/a"}
print(json.dumps(["length in second call", s, [["write", args]], rest, False]))
s = data["OPEN"] + "\n" + invoke("write", value("path", "/a"), end="")
s += '<' + data["D"] + ' parameter name="content" string="true">A\n' + data["EXAMPLE"]
print(json.dumps(["limit in example", s, [], s, False]))
for words in ("{'a': 1}", '{"a": NaN}', '{"a": 1} x', "[1, 2"):
    s = data["block"](invoke("edit", value("change", words, "false"), value("note", "n")))
    print(json.dumps(["invalid json argument", s, [["edit", {"change": words, "note": "n"}]], "", True]))
