#!/bin/sh
set -eu

echo "Kubernetes: restore the previous ReplicaSet"
kubectl -n water rollout undo deployment/water-api

if [ -n "${ECS_CLUSTER:-}" ] && [ -n "${PREVIOUS_TASK_DEFINITION:-}" ]; then
  echo "ECS: point the service at the previous task definition"
  aws ecs update-service \
    --cluster "$ECS_CLUSTER" \
    --service water-api \
    --task-definition "$PREVIOUS_TASK_DEFINITION"
fi
