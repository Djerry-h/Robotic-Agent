#!/usr/bin/env bash
export CALVIN_PYTHON="${CALVIN_PYTHON:-python}"
mkdir -p logs
set -e
unset LD_LIBRARY_PATH
"$CALVIN_PYTHON" calvin_intent.py prefix > logs/prefix.log 2>&1
if "$CALVIN_PYTHON" -c 'import sys,json; sys.exit(not json.load(open("prefix-result.json"))["eligible"])'; then
   "$CALVIN_PYTHON" calvin_intent.py control > logs/control.log 2>&1 & p=$!
   "$CALVIN_PYTHON" calvin_intent.py insert > logs/insert.log 2>&1 & q=$!
   wait "$p"
   wait "$q"
fi
