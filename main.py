import sys

from torchannel.cli import run

if __name__ == "__main__":
    # Historical default: `python main.py` alone runs ./config.yaml
    sys.exit(run(sys.argv[1:] or ["config.yaml"]))
