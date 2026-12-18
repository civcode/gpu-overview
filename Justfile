# Justfile
# See https://github.com/casey/just for more information

set shell := ["bash", "-cu"]

run:
    python3 gpu_overview.py --watch 1 --amd-temperature edge
