import argparse
import asyncio
import random

from datetime import datetime, timezone

from agent_config import CONFIGURATIONS

from benchmark_runner import (
    run_benchmark,
    save_json,
    PROJECT_ROOT
)


EXPERIMENTS_DIR = (
    PROJECT_ROOT / "outputs" / "experiments"
)


async def run_ablation(
    model="gpt-5.4-mini",
    repeats=3,
    seed=42
):

    if repeats < 1:
        raise ValueError("Repeats must be positive.")

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    experiment_dir = (
        EXPERIMENTS_DIR / f"ablation_{timestamp}"
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    rng = random.Random(seed)

    schedule = []

    for repeat in range(1, repeats + 1):

        configurations = list(CONFIGURATIONS)

        rng.shuffle(configurations)

        for configuration in configurations:

            schedule.append({
                "repeat": repeat,
                "configuration": configuration
            })

    manifest = {
        "experiment": "component_ablation",
        "model": model,
        "repeats": repeats,
        "seed": seed,
        "schedule": schedule,
        "runs": []
    }

    manifest_path = (
        experiment_dir / "manifest.json"
    )

    save_json(manifest_path, manifest)

    for i, condition in enumerate(schedule, start=1):

        configuration = condition["configuration"]

        print(
            f"\n===== ABLATION RUN "
            f"{i}/{len(schedule)} ====="
        )

        print(condition)

        entry = {
            **condition
        }

        try:

            run_dir = await run_benchmark(
                configuration=configuration,
                model=model
            )

            entry["status"] = "finished"
            entry["run_dir"] = str(
                run_dir.relative_to(PROJECT_ROOT)
            )

        except Exception as error:

            entry["status"] = "failed"
            entry["error"] = str(error)

        manifest["runs"].append(entry)

        save_json(manifest_path, manifest)

    print("\nExperiment manifest:")
    print(manifest_path)

    return experiment_dir


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "-m",
        "--model",
        default="gpt-5.4-mini"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    asyncio.run(
        run_ablation(
            model=args.model,
            repeats=args.repeats,
            seed=args.seed
        )
    )


if __name__ == "__main__":
    main()
