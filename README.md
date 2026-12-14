# Acoustic Rain Gauge — research branch
### Inspired from [ICFOSS Acoustic rain gauge](https://github.com/cksajil/rainfall_monitor)

An acoustic rain gauge estimates rainfall from the sound of rain drops on a plate, recorded by a USB
microphone on a Raspberry Pi. A Davis AeroCone tipping-bucket gauge next to it provides the
reference labels.

This branch contains only the research workflow: **data collection, dataset preparation, training,
test inference, evaluation and benchmarking**. The field-device code (moisture gating, battery
monitoring, LoRaWAN / InfluxDB reporting, systemd service) lives in the
[`deployment`](../../tree/deployment) branch.

See [docs/system.md](docs/system.md) for how the system works (data flow, timing, dataset
building, models, evaluation) and its known limitations.

<img src="assets/experiment_setup.jpeg" alt="Experiment Setup" width="500"/>

## Layout

```
config/config.yaml     all settings (audio, dataset, features, training, benchmark)
raingauge/             python package, run with `python -m raingauge <command>`
  cli.py               command line
  audio.py             gap-free arecord recording into wav clips / windows
  davis.py             Davis tipping-bucket gauge (GPIO) -> label CSV
  collect.py           data collection session on the Pi
  dataset.py           pair clips with labels, cut windows, balance, split
  features.py          stft / mfcc / chroma / logmel
  models.py            baselines (cnn_lstm, lstm) + edge models (ds_cnn, ds_cnn_attn, tcn,
                       crnn_small, segment_cnn)
  edge.py              TFLite export, model size and latency
  estimator.py         load a model, estimate rainfall from audio
  train.py, evaluate.py, infer.py, benchmark.py
scripts/setup_pi.sh    install recording dependencies on the Raspberry Pi
test/                  unit + integration tests (hardware tests are opt-in)
```

Generated folders (git-ignored): `data/` recorded sessions, `datasets/` prepared datasets,
`runs/` training runs and benchmarks, `logs/`, `model/` downloaded weights.

## Setup

Training machine:
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Raspberry Pi (data collection / live test inference):
```bash
./scripts/setup_pi.sh
arecord -l        # check the USB microphone is listed
```

## Workflow

Global options come before the command: `--config FILE`, `--set section.key=value` (repeatable),
`--log-level DEBUG`. Every command has `--help`.

### 1. Collect data (Raspberry Pi)
```bash
python -m raingauge collect --hours 168
```
Creates `data/<session>/` with `wav/` (10 s clips named by start time,
`2023_11_06_16_13_11_011224.wav`), `davis_label.csv` (`time, rainfall` every `window_sec` = 180 s)
and `collect.log`. Options: `--no-davis` (audio only), `--infer --run runs/<run>` (also log live
model estimates to `estimates.csv`).

### 2. Prepare a dataset
```bash
python -m raingauge prepare --session data/<session1> --session data/<session2> --out datasets/enc3
# or any folder of clips + label CSV, e.g. the Kaggle data:
python -m raingauge prepare --audio-dir rainfall_sound_8k --labels rain_data_mechanical.csv --out datasets/kaggle
```
For each label the clips overlapping its 180 s window are trimmed and stitched; the last
`seq_len` samples (171 s) are saved as `windows/<time>.npy` and listed in `index.csv`. Windows
with too little audio are skipped and the Davis gauge's spurious 06:00 tip is dropped
(`dataset.false_tip_filter`). Clips with another sampling rate are resampled.

### 3. Train
```bash
python -m raingauge train --dataset datasets/enc3                     # stft + cnn_lstm (config)
python -m raingauge train --dataset datasets/enc3 --feature mfcc --model lstm --epochs 50
```
Dry windows are subsampled to `train.zero_ratio` × rainy windows, then split randomly
(`train.test_size`, `train.seed`). The run folder `runs/<time>_<feature>_<model>/` holds
`model.weights.h5` (best validation loss), `run.json`, `history.csv`, `loss.png`,
`train.csv` / `test.csv` and the test-set evaluation.

> `cnn_lstm` on the full STFT (1025 × 2672) needs a lot of GPU memory; on a 4 GB card use
> `--batch-size 1` or `2`.

### 4. Test inference
```bash
python -m raingauge infer --audio-dir data/<session>/wav --run runs/<run>    # offline
python -m raingauge infer --live --hours 2 --run runs/<run>                  # Pi microphone
python -m raingauge infer --audio-dir <dir> --weights model/seq_stft_enc3.hdf5  # older weight files
```
Writes `time, rainfall_estimate` rows (default `logs/estimates_<time>.csv`). Without `--run`,
`--weights` (or `infer.weights`) is loaded with `infer.feature` / `infer.model`.

### 5. Evaluate
```bash
python -m raingauge evaluate --run runs/<run>                          # its test split
python -m raingauge evaluate --run runs/<run> --dataset datasets/other  # a whole other dataset
python -m raingauge evaluate --estimates estimates.csv --labels data/<session>/davis_label.csv
```
Reports MAE, RMSE, R², Pearson / Spearman correlation, MAPE on rainy windows and total rainfall
error, and writes `predictions.csv`, `metrics.json` and `scatter.png`.

### 6. Benchmark features and models
```bash
python -m raingauge benchmark --dataset datasets/enc3
python -m raingauge benchmark --dataset datasets/enc3 --only logmel_ds_cnn,logmel_tcn --epochs 10
```
Trains, evaluates and profiles every entry of `benchmark.experiments` (any `train.*` key can be
set per experiment) on the same split. Writes `runs/benchmark_<time>/summary.csv` / `summary.md`,
sorted by MAE, with accuracy next to parameters, TFLite size and latency. A failing experiment is
recorded in the `error` column and the others continue. See
[docs/system.md](docs/system.md#7-models-modelspy) for the edge model designs.

### 7. Profile for the edge device
```bash
python -m raingauge profile --run runs/<run>    # on the PC, or on the Pi for real latencies
```
Exports `model.tflite` (dynamic-range int8) and writes `efficiency.json`: parameters, file size,
model latency and feature-extraction latency (one thread). `train` does this automatically.

## Tests
```bash
pytest                 # unit + integration (synthetic data, CPU)
pytest -m hardware     # on the Pi with the microphone connected
```

## Datasets on Kaggle
1. [Rain_Data_Master_2023](https://www.kaggle.com/datasets/sajilck/rain-data-master-2023) — all audio
   recordings and mechanical gauge readings (10 s and 3 s clips, 48 kHz and 8 kHz).
2. [Rain_Data_Master_8K](https://www.kaggle.com/datasets/sajilck/rain-data-master-8k) — the same,
   downsampled to 8 kHz.

## Results (original notebooks)

| Epochs | Model | Features | MAPE   | R²     | Correlation |
|--------|-------|----------|--------|--------|-------------|
| 25     | LSTM  | STFT     | 15.76% | 0.9683 | 0.9033      |
| 25     | LSTM  | Chroma   | 45.15% | 0.9700 | 0.1982      |
| 25     | LSTM  | MFCC     | 96.53% | 0.3418 | 0.4469      |

## Hardware
* USB microphone (Jieli Technology UACDemoV1.0)
* [Davis AeroCone 6466M](https://www.amazon.de/-/en/Davis-AeroCone-6466M-Gauge-Sensor/dp/B08629NFVG)
  tipping-bucket rain gauge (0.2 mm per tip) on BCM pin 13
* Raspberry Pi 4 — see [docs/help.md](docs/help.md) for OS and network notes

## License
MIT — see [LICENSE](LICENSE).
