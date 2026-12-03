"""Local test harness for the solver - mirrors how the QCentroid platform
calls qcentroid.py::run(), but runs on your machine against a local fixture.

Static by design: it never needs editing to try a different scenario - swap
the "data"/"solver_params" values in input.json instead. The platform does not
read this file or input.json at all; it always supplies its own input_data
from the use case's dataset when a job runs.

Usage:
    python app.py
"""

input_file_name = "input.json"

import json

with open(input_file_name) as f:
    input_data = json.load(f)

data = input_data["data"]
extra_arguments = input_data.get("extra_arguments", {})
solver_params = input_data.get("solver_params", {})

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

from qcentroid import run

result = run(data, solver_params, extra_arguments)

print(json.dumps(result, indent=2))
