# Kubernetes

The inference API runs as a Deployment of two replicas behind a ClusterIP
Service. This was demonstrated on minikube (Kubernetes 1.37, Docker driver).
The full terminal output is in
[docs/evidence/kubernetes/demo.txt](../docs/evidence/kubernetes/demo.txt).

## Run it on minikube

```sh
python -m src.registry export <version> --output model
docker build -f docker/Dockerfile.api -t water-api:local .
minikube start --memory=3072 --cpus=2
minikube image load water-api:local
kubectl apply -f k8s/namespace.yaml -f k8s/api-deployment.yaml -f k8s/api-service.yaml
kubectl -n water rollout status deployment/water-api
kubectl -n water port-forward svc/water-api 8080:80   # then curl http://127.0.0.1:8080/health
```

With kind, use `kind load docker-image water-api:local` in place of
`minikube image load`. The image already contains the approved model, so no
volume is needed.

## Health checks

| Probe | Purpose | Setting |
| --- | --- | --- |
| `startupProbe` | Wait for the random forest to load | `/health` every 5 s, up to 2 minutes |
| `readinessProbe` | Remove a pod from the Service while it cannot answer | `/health` every 5 s, 3 s timeout, 2 failures |
| `livenessProbe` | Restart a hung container | `/health` every 15 s, 3 s timeout, 3 failures |

The first version had no startup probe and a 1 s timeout. On minikube the model
load took long enough that the liveness probe restarted healthy containers
during startup. The startup probe fixed that. In the evidence run, the only
restart is the one caused on purpose.

## What the demonstration shows

1. **Two replicas, both ready.** The Service has two endpoints.
2. **Load balancing.** Sixty requests from a pod inside the cluster to
   `water-api.water.svc.cluster.local` all returned 200 and were split 33/27
   between the pods, according to each pod's own `/metrics` counter.
3. **Failed container restarted.** `kill 1` inside one container stops
   gunicorn. The kubelet restarts the container (`RESTARTS` becomes 1), and
   readiness takes the pod out of the Service until it answers again.
4. **Failed pod replaced.** Deleting a pod makes the ReplicaSet create a new
   one, and the Deployment returns to 2/2 available.
5. **Scaling.** `kubectl scale --replicas=3` adds a third endpoint, and scaling
   back to 2 removes it.

## How load balancing works here

The Service gets a stable virtual IP and DNS name. kube-proxy programs the node
so that each new TCP connection to that IP goes to one of the ready endpoints,
chosen at random. Only pods that pass the readiness probe are endpoints, so a
restarting pod receives no traffic. Balancing is per connection, not per
request. A client that keeps one connection open sends all its requests to one
pod, which is why the split is close to even but not exact.

## Remaining limitations

- **Metrics per pod.** Each replica has its own Prometheus counters. The
  Compose Prometheus scrapes one API container. In the cluster you would scrape
  every pod, for example with pod annotations or a ServiceMonitor, and sum
  across them. That is not set up here.
- **No external entry point.** The Service is ClusterIP and is reached with
  `port-forward`. A real deployment needs an Ingress or a LoadBalancer Service
  with TLS and authentication. On AWS, the ECS task fills this role for the
  course.
- **No autoscaling.** The replica count is fixed. A HorizontalPodAutoscaler on
  CPU would need metrics-server (enabled on this minikube) and tuned limits.
- **One gunicorn worker per pod.** Scaling happens through replicas. A slow
  request blocks that pod's other requests until it finishes.
- **Single node.** minikube runs one node, so losing the node loses every
  replica. A real cluster spreads replicas across nodes and zones.
- **Model in the image.** Changing the model means building and rolling out a
  new image. `kubectl -n water rollout undo deployment/water-api` (in
  `scripts/rollback.sh`) restores the previous ReplicaSet, and with it the
  previous model.
