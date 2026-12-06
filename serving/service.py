import os

import bentoml

from src.api import INFO_PATH, MODEL_PATH, load_bundle, score_request


@bentoml.service(name="water_quality_risk")
class WaterQualityService:
    def __init__(self) -> None:
        self.model, self.info = load_bundle(
            os.environ.get("WATER_MODEL_PATH", MODEL_PATH),
            os.environ.get("WATER_MODEL_INFO", INFO_PATH),
        )

    @bentoml.api
    def health(self) -> dict:
        return {"status": "ok", "model_version": self.info["model_version"]}

    @bentoml.api
    def predict(self, payload: dict) -> dict:
        try:
            return score_request(self.model, self.info, payload)
        except ValueError as error:
            raise bentoml.exceptions.BadInput(str(error)) from error
