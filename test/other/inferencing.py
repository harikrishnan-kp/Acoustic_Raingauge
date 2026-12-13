"""
Offline inference on a folder of recorded wav clips.

Clips are grouped in chronological order into windows of
``infer_interval_sec / sample_duration_sec`` files (18 x 10 s by default) and
the model estimate for each window is written to a CSV, timestamped with the
end of the window's last clip.

Usage (from the repo root):
    python3 test/other/inferencing.py <audio_dir> <output_csv> [--model model/seq_stft_enc3.hdf5]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import argparse
from datetime import datetime, timedelta
from os import listdir, path

from core.model import RainfallEstimator
from utils.helper import config
from utils.logging import append_csv, format_csv_time


def extract_timestamp_from_filename(filename: str) -> datetime:
    return datetime.strptime(filename.split(".")[0], "%Y_%m_%d_%H_%M_%S_%f")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_dir")
    parser.add_argument("output_csv")
    parser.add_argument("--model", default=config["infer_model_name"],
                        help="weight file (absolute, or relative to model/)")
    args = parser.parse_args()

    clips_per_window = int(config["infer_interval_sec"] // config["sample_duration_sec"])
    estimator = RainfallEstimator(weight_file=args.model)

    wav_files = sorted(f for f in listdir(args.audio_dir) if f.endswith(".wav"))
    window = []
    for wav in wav_files:
        window.append(path.join(args.audio_dir, wav))
        if len(window) == clips_per_window:
            end_time = extract_timestamp_from_filename(wav) + timedelta(seconds=config["sample_duration_sec"])
            rain = estimator.estimate_rainfall_from_files(window)
            append_csv(args.output_csv, ["time_stamp", "estimated_rainfall"], [format_csv_time(end_time), rain])
            print(end_time, "rainfall_estimated:", rain)
            window.clear()


if __name__ == "__main__":
    main()
