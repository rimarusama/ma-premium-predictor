"""The web app re-implements the model in JavaScript. Run that code in Node and check it agrees with Python."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from dealpremium.clean import SECTOR_GROUP
from dealpremium.cli import predict_from_model

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_js_matches_python(tmp_path):
    html = (APP / "index.html").read_text()
    core = re.search(r'<script id="model-core">(.*?)</script>', html, re.S).group(1)
    model = json.loads((APP / "model.json").read_text())
    deals = json.loads((APP / "deals.json").read_text())
    for d in deals:
        d["high_rate_era"] = int(d["announce_date"] >= model["rate_hike_start"])

    harness = tmp_path / "run.js"
    harness.write_text(
        "const window = {};\n" + core +
        "\nconst fs = require('fs');"
        f"\nconst m = JSON.parse(fs.readFileSync({json.dumps(str(APP / 'model.json'))}, 'utf8'));"
        f"\nconst deals = {json.dumps(deals)};"
        "\nconsole.log(JSON.stringify(deals.map(d => window.DealModel.predict(m, d))));"
    )
    js = json.loads(subprocess.run(["node", str(harness)], capture_output=True, text=True, check=True).stdout)

    for d, j in zip(deals, js):
        py = predict_from_model(model, sector_group=SECTOR_GROUP[d["sector"]], buyer_type=d["buyer_type"],
                                consideration=d["consideration"], cvr=d["cvr"],
                                deal_value_bn=d["deal_value_bn"], high_rate_era=d["high_rate_era"])
        assert j["pct"] == pytest.approx(py["premium_pct"], abs=1e-6), d["target"]
        assert j["lo"] == pytest.approx(py["low_pct"], abs=1e-6)
        assert j["hi"] == pytest.approx(py["high_pct"], abs=1e-6)
