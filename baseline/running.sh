#!/bin/bash

result_file=$1

rm -rf "behaviors"
rm -rf "data"
rm -rf "vectors"

mkdir "behaviors"
mkdir "data"
mkdir "vectors"


uv run python "baseline/generator.py"
uv run python "baseline/vector.py"
uv run python "baseline/behavior.py"
uv run python "baseline/behavior.py"
uv run python "baseline/final.py" "$result_file"
uv run python "baseline/final.py" "$result_file"
