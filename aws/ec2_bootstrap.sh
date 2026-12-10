#!/usr/bin/env bash
# PropVal Analytics — EC2 (Ubuntu 24.04, t3.micro) bootstrap for the FastAPI container.
#
# On the instance (after `ssh -i propval-key.pem ubuntu@<EC2_PUBLIC_IP>`):
#   git clone https://github.com/<you>/propval-mlops-a03.git && cd propval-mlops-a03
#   # from your laptop, copy the champion model (it is not in Git):
#   #   scp -i propval-key.pem -r artifacts/champion ubuntu@<EC2_PUBLIC_IP>:~/propval-mlops-a03/artifacts/
#   bash aws/ec2_bootstrap.sh local       # INFERENCE_MODE=local
#   bash aws/ec2_bootstrap.sh sagemaker   # INFERENCE_MODE=sagemaker (needs IAM role on the instance)
set -euo pipefail

MODE="${1:-local}"
IMAGE="propval-api:1.0.0"
REGION="${AWS_REGION:-us-east-1}"
ENDPOINT="${SAGEMAKER_ENDPOINT_NAME:-propval-serverless-endpoint}"

if ! command -v docker >/dev/null 2>&1; then
  echo ">> Installing Docker Engine"
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin
  sudo usermod -aG docker "$USER"
fi

test -f artifacts/champion/model.joblib || { echo "artifacts/champion/model.joblib missing — scp it first"; exit 1; }

# t3.micro has 1 GB RAM: add swap so the image build does not run out of memory.
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
fi

echo ">> Building $IMAGE"
sudo docker build -t "$IMAGE" .

sudo docker rm -f propval-api >/dev/null 2>&1 || true
echo ">> Starting container (INFERENCE_MODE=$MODE)"
if [ "$MODE" = "sagemaker" ]; then
  sudo docker run -d --name propval-api --restart unless-stopped -p 8000:8000 \
    -e INFERENCE_MODE=sagemaker \
    -e SAGEMAKER_ENDPOINT_NAME="$ENDPOINT" \
    -e AWS_REGION="$REGION" \
    "$IMAGE"
else
  sudo docker run -d --name propval-api --restart unless-stopped -p 8000:8000 \
    -e INFERENCE_MODE=local \
    "$IMAGE"
fi

sleep 5
sudo docker ps --filter name=propval-api
curl -s http://127.0.0.1:8000/health && echo
