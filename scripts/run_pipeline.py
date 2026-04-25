import argparse

from src.pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser(description="Run ML pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pipeline.yaml",
        help="Path to config file"
        )
    args = parser.parse_args()
    run_pipeline(config_path=args.config)

if __name__ == "__main__":
    main()  