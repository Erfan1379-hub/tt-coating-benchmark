#!/bin/bash
# sequential queue; every script skips seeds already on disk, so it can be re-run safely
cd "$(dirname "$0")/.."
while pgrep -f cvar_nm_starts.py > /dev/null; do sleep 5; done
python3 tools/cvar_warm.py EB 0 10
python3 tools/cvar_warm.py MS 0 10
python3 tools/cvar_study.py EB 5 20
python3 tools/cvar_study.py MS 6 20
echo QUEUE_DONE
