#!/bin/bash
rm -f /tmp/.X99-lock
Xvfb :99 -screen 0 1280x1024x24 -ac &
sleep 2
x11vnc -display :99 -nopw -listen 0.0.0.0 -xkb -forever -shared &
sleep 1
websockify --web=/usr/share/novnc 6080 localhost:5900 &
sleep 1
echo "noVNC ready at port 6080"
exec "$@"