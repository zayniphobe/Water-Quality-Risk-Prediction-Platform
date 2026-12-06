#!/bin/sh
set -eu

echo "Build a local Bento from serving/service.py"
bentoml build

echo "Serve it on port 3000. Stop it with Ctrl-C."
bentoml serve serving.service:WaterQualityService --port 3000
