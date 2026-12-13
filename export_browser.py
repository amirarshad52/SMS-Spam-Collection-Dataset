from model import ROOT, load
import json


def build():
    data = json.dumps(load(), separators=(",", ":"))
    (ROOT / "weights.js").write_text("const weights=" + data + ";\n", encoding="utf8")


if __name__ == "__main__":
    build()
