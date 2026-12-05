import shutil

from src.config import REGISTERED_MODEL, model_path, production_path, tracking_uri


def require_passed(tags: dict) -> None:
    if tags.get("quality_check") != "passed":
        raise ValueError("candidate failed the holdout quality check")


def promote() -> dict:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri())
    candidate = client.get_model_version_by_alias(REGISTERED_MODEL, "candidate")
    run = client.get_run(candidate.run_id)
    require_passed(run.data.tags)
    client.set_registered_model_alias(REGISTERED_MODEL, "production", candidate.version)
    destination = production_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path(), destination)
    print(f"promoted version {candidate.version} run {candidate.run_id}")
    return {"version": candidate.version, "run_id": candidate.run_id}


if __name__ == "__main__":
    promote()
