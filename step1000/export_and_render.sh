#!/usr/bin/env bash
export CALVIN_PYTHON="${CALVIN_PYTHON:-python}"
mkdir -p logs
set -e
while ! [[ -s control-result.json && -s insert-result.json ]]; do
  sleep 5
done
"$CALVIN_PYTHON" export_calvin.py > logs/export.log 2>&1
"$CALVIN_PYTHON" render_pair.py control > logs/control-render.log 2>&1 & a=$!
"$CALVIN_PYTHON" render_pair.py insert > logs/insert-render.log 2>&1 & b=$!
wait "$a"
wait "$b"
ffmpeg -loglevel error -y -i control-panel.mp4 -i insert-panel.mp4 -filter_complex '[0:v][1:v]hstack=inputs=2' -c:v libx264 -threads 3 -crf 20 -pix_fmt yuv420p -movflags +faststart video-working.mp4
mv video-working.mp4 calvin-intent-replay.mp4
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames:format=duration -of default=nw=1 calvin-intent-replay.mp4 > logs/video-metadata.log
sha256sum calvin-intent-replay.mp4 calvin-intent-results.json > checksums.sha256
