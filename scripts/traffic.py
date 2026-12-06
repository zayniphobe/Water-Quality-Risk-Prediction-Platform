"""Send prediction traffic to the API for monitoring and alert demonstrations.

Valid requests are real rows from the dataset. With --error-share, that
fraction of requests drops a required field, which simulates an upstream
data-quality break and drives the WaterApiErrorRate alert.

    python -m scripts.traffic --minutes 3                    # healthy traffic
    python -m scripts.traffic --minutes 4 --error-share 0.5  # fire the alert
"""
import argparse
import csv
import json
import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.data import FEATURES, OPTIONAL


def rows(path):
    with open(path, newline="") as handle:
        for record in csv.DictReader(handle):
            yield {name: (float(record[name]) if record[name] else None) for name in FEATURES}


def post(url, body):
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=5) as response:
            return response.status
    except HTTPError as error:
        return error.code
    except (TimeoutError, URLError, ConnectionError):
        return "no_response"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--data", default="data/raw/water_potability.csv")
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--rate", type=float, default=5.0, help="requests per second")
    parser.add_argument("--error-share", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    generator = random.Random(args.seed)
    samples = list(rows(args.data))
    required = [name for name in FEATURES if name not in OPTIONAL]
    deadline = time.monotonic() + args.minutes * 60
    counts = {}
    while time.monotonic() < deadline:
        body = dict(generator.choice(samples))
        for name in OPTIONAL:
            body.setdefault(name, None)
        if any(body[name] is None for name in required):
            continue
        if generator.random() < args.error_share:
            del body[generator.choice(required)]
        status = post(args.url, body)
        counts[status] = counts.get(status, 0) + 1
        time.sleep(1 / args.rate)
    print(json.dumps({"sent": sum(counts.values()), "by_status": counts}))


if __name__ == "__main__":
    main()
