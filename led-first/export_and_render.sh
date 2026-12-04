#!/usr/bin/env bash
export CALVIN_PYTHON="${CALVIN_PYTHON:-python}"
mkdir -p logs
set -e
while ! [[ -s led-result.json ]]; do
  sleep 5
done
"$CALVIN_PYTHON" export_calvin.py > logs/export.log 2>&1
"$CALVIN_PYTHON" render_pair.py control > logs/control-render.log 2>&1 & a=$!
"$CALVIN_PYTHON" render_pair.py led > logs/led-render.log 2>&1 & b=$!
wait "$a"
wait "$b"
ffmpeg -loglevel error -y -i control-panel.mp4 -i led-panel.mp4 -filter_complex '[0:v][1:v]hstack=inputs=2' -c:v libx264 -threads 3 -crf 20 -pix_fmt yuv420p -movflags +faststart video-working.mp4
mv video-working.mp4 calvin-led-first-replay.mp4
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames:format=duration -of default=nw=1 calvin-led-first-replay.mp4 > logs/video-metadata.log
frame=$("$CALVIN_PYTHON" -c 'import json; d=json.load(open("led-result.json")); print(next(((r["tick"]+12)/30 for r in d["milestones"] if r["task"]=="turn_on_led"), min(15,d["end_tick"]/30)))')
ffmpeg -loglevel error -y -ss "$frame" -i calvin-led-first-replay.mp4 -frames:v 1 -vf scale=950:-2 -q:v 4 led-first-preview.jpg
sha256sum calvin-led-first-replay.mp4 calvin-intent-results.json > checksums.sha256
tar -cf led-first-transfer.tar calvin-led-first-replay.mp4 calvin-intent-results.json led-first-preview.jpg checksums.sha256
