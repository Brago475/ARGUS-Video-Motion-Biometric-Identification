#!/usr/bin/env bash
# ARGUS Live Testing: builds the notebook in live/ and starts Jupyter.
#
# The notebook source is notebooks/argus_live_testing.py (tracked by Git).
# The runnable copy goes in live/ (ignored by Git), so running it never
# blocks a git pull. Run it from the project folder: bash scripts/live.sh

cd "$(dirname "$0")/.." || exit 1
mkdir -p live

SRC=notebooks/argus_live_testing.py
NB=live/argus_live_testing.ipynb

if [ -f "$NB" ]; then
    # update the code cells, keep the results from the last run
    jupytext --update --to notebook "$SRC" -o "$NB"
else
    jupytext --to notebook "$SRC" -o "$NB"
fi

echo
echo "Open live/argus_live_testing.ipynb in Jupyter. Press Ctrl + C here to stop."
echo
jupyter lab --no-browser --port 8888