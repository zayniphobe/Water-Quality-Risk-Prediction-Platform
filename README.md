# Water Quality Risk Prediction Platform

We use public water chemistry measurements to estimate the risk that a sample
belongs to the class labelled unsuitable for drinking. The output is for a
course demonstration. Water safety decisions require accredited testing.

## Team responsibilities

**Member 1, Zayan Mehmood:** Dataset, validation, preprocessing, Feast,
DVC and DagsHub, model training, tuning, evaluation, MLflow, and the training
workflow in Airflow and Kubeflow. Owns tests for these components.

**Member 2:** Flask and BentoML, Docker and Compose for serving, GitHub Actions
and security scans, AWS deployment, inference scaling in Kubernetes, and
Prometheus, Grafana and CloudWatch. Owns API and deployment tests, feedback,
drift alerts, and the retraining and rollback demonstration using the shared
training workflow.

Both members review the shared interface, integrate the system, assemble the
report and take part in the demonstration.
