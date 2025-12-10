import argparse
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model .zip file")
    parser.add_argument("--bins", type=int, default=16)
    args = parser.parse_args()

    print(args.bins, args.model)
    print(os.path.dirname(args.model))

    