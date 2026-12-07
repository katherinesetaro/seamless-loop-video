#!/bin/bash
# Usage: bash verify-gyre-spec.sh "<video.mp4>"   (read-only; samples 90 s at start and 120 s mid-file, does NOT scan all hours)
F="$1"
echo "== codecs / rate =="; ffprobe -v error -show_entries stream=index,codec_type,codec_name,profile,r_frame_rate,avg_frame_rate,width,height -of default=nw=1 "$F"
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$F"); MID=$(awk -v d=$D 'BEGIN{printf "%d", d/2}')
for S in 0 $MID; do
  echo "== sample at ${S}s (+120 s) =="
  ffprobe -v error -select_streams v:0 -read_intervals "${S}%+120" -show_entries packet=pts_time,flags -of csv=p=0 "$F" > /tmp/_s.csv
  cut -d, -f1 /tmp/_s.csv | sort -g | awk 'NR>1{k=sprintf("%.5f",$1-p); c[k]++} {p=$1;n++} END{print "frames",n; for(k in c) print " delta",k,"x",c[k]}'
  awk -F, '$2 ~ /K/ {print $1}' /tmp/_s.csv | sort -g | awk 'NR>1{k=sprintf("%.4f",$1-p); c[k]++} {p=$1;n++} END{print "keyframes",n; for(k in c) print " interval",k,"x",c[k]}'
done
echo "PASS needs: h264, aac, r_frame_rate=30/1, every frame delta 0.03333, every keyframe interval 2.0000"
