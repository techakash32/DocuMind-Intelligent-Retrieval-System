#!/usr/bin/env bash
# Simple deploy script for an EC2 instance running Docker + Docker Compose.
# Usage: ./deploy.sh
set -euo pipefail

APP_DIR="/opt/documind"
REPO_URL="git@github.com:yourusername/documind.git"

echo "==> Pulling latest code..."
if [ -d "$APP_DIR" ]; then
  cd "$APP_DIR" && git pull
else
  git clone "$REPO_URL" "$APP_DIR"
  cd "$APP_DIR"
fi

echo "==> Rebuilding and restarting containers..."
docker compose -f infra/docker-compose.yml down
docker compose -f infra/docker-compose.yml up -d --build

echo "==> Pulling required Ollama model..."
docker exec documind-ollama ollama pull "${OLLAMA_LLM_MODEL:-qwen2.5:7b}"; docker exec documind-ollama ollama pull "${OLLAMA_VISION_MODEL:-qwen3.5:4b}"

echo "==> Waiting for API health check..."
for i in {1..15}; do
  if curl -sf http://localhost:8000/health > /dev/null; then
    echo "API is up."
    exit 0
  fi
  sleep 2
done

echo "API did not become healthy in time." >&2
exit 1
