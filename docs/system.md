# System design — acoustic rain gauge (research branch)

This document describes how the research system on the `dev` branch works: the hardware,
the data it produces, how a dataset is built, the models, and how runs are trained, evaluated and
compared. For the commands themselves, see the [README](../README.md). The field-device software
lives in the `deployment` branch and is not covered here.

## 1. Overview

The rain gauge estimates rainfall from the sound of rain drops hitting a plate. A Raspberry Pi
records that sound through a USB microphone. A Davis tipping-bucket gauge mounted next to it
measures the real rainfall, and its readings are the labels used to train a regression model
(audio window → mm of rain).

```mermaid
flowchart LR
    subgraph Pi["Raspberry Pi — collect"]
        MIC[USB mic] -->|arecord| REC[AudioRecorder]
        DAVIS[Davis gauge] -->|GPIO interrupt| DG[DavisRainGauge]
        REC --> WAV[(wav/ 10 s clips)]
        DG --> LBL[(davis_label.csv)]
    end
    subgraph WS["Workstation"]
        WAV --> PREP[prepare]
        LBL --> PREP
        PREP --> DS[(datasets/NAME)]
        DS --> TRAIN[train] --> RUN[(runs/RUN)]
        DS --> BENCH[benchmark] --> SUM[(summary.csv/md)]
        RUN --> PROF[profile] --> TFL[(model.tflite)]
        RUN --> EVAL[evaluate]
        RUN --> INFER[infer]
    end
    INFER -->|estimates.csv| EVAL
    LBL --> EVAL
```

| Stage | Where it runs | Module | Output |
|---|---|---|---|
| Collect | Pi | `collect.py`, `audio.py`, `davis.py` | `data/<session>/` |
| Prepare | Workstation | `dataset.py` | `datasets/<name>/` |
| Train | Workstation (GPU) | `train.py`, `features.py`, `models.py` | `runs/<run>/` |
| Infer | Workstation or Pi | `infer.py`, `estimator.py` | `estimates.csv` |
| Evaluate | Workstation | `evaluate.py` | `metrics.json`, `predictions.csv`, plots |
| Benchmark | Workstation | `benchmark.py` | `runs/benchmark_<time>/` |
| Profile | Workstation or Pi | `edge.py` | `model.tflite`, `efficiency.json` |

`cli.py` is the single entry point for every stage (`python -m raingauge <command>`), and
`config/config.yaml` holds all the settings.

## 2. Hardware

| Part | Role | Interface |
|---|---|---|
| Raspberry Pi 4 | Records audio and labels; can also run live test inference | — |
| USB microphone (Jieli UACDemoV1.0) | Sound of the rain on the plate | ALSA default capture device |
| Davis AeroCone 6466M | Reference rainfall, 0.2 mm per bucket tip | Reed switch on BCM pin 13, rising edge |

Only the microphone and the Davis gauge are used for research. The moisture sensor, battery
monitor and LoRa radio belong to the deployment branch.

## 3. Timing model

Everything is aligned to **`window_sec` = 180 s**. This is both the Davis logging interval and the
length of audio behind each estimate.

```
time ───────────────────────────────────────────────────────────────▶
clips   |10s|10s|10s| ... |10s|10s|10s| ... (continuous, no gaps)
labels  ─────────────── t₀ ──────────────── t₁ ───────────────── t₂
window                  [ t₁ − 180 s , t₁ )  →  rainfall at t₁
model input                  └── last 171 s (seq_len = 1 368 000 @ 8 kHz)
```

* The Davis gauge writes a row `time, rainfall` at the **end** of each interval. That rainfall
  belongs to the 180 s before `time`.
* The model sees only the **last 171 s** of the window (`dataset.seq_len`). This is inherited from
  the original model, which was trained on 171 s inputs; the 9 s margin absorbs clips that
  are missing or late at the window edges.

## 4. Data collection (`collect`)

### Audio — `audio.AudioRecorder`
* Runs one long-lived `arecord -t raw -f S32 -r 8000 -c 1 -` process and reads its stdout in
  fixed-size chunks of `clip_sec` (10 s). Because the stream never restarts between clips, the
  recording has **no gaps**. If `arecord` dies, it is restarted after 5 s and the error is logged
  with the last lines of its stderr.
* Each chunk is written to `wav/<clip start time>.wav` as raw PCM (S32 or S16).
* For live inference, chunks are also converted to float32 in [-1, 1). The scaling is the same as
  `librosa.load`, so live audio and training audio match. The chunks are accumulated into
  `window_sec` windows on a queue that holds at most 2 windows. If inference falls behind, the
  oldest window is dropped and a warning is logged.

### Labels — `davis.DavisRainGauge`
* A GPIO rising-edge interrupt (50 ms debounce) increments a counter under a lock.
* Every `window_sec` the counter is read and reset atomically, converted to mm
  (`count × bucket_mm`), and appended to `davis_label.csv`.
* More than `max_tips_per_interval` (50) tips in one interval is treated as electrical noise: the
  count is reset.

### Session folder
```
data/2026_12_14_09_57_46_066732/
  wav/2026_12_14_09_57_46_066732.wav ...   10 s clips, named by start time
  davis_label.csv                           time,rainfall
  estimates.csv                             time,rainfall_estimate   (only with --infer)
  collect.log
```
Time formats: file names use `%Y_%m_%d_%H_%M_%S_%f`; CSV `time` columns use
`%Y-%m-%d %H:%M:%S.%f` (local time on the Pi). Correct alignment depends on the Pi's clock being
right, so keep NTP enabled.

## 5. Dataset preparation (`prepare`)

Inputs are one or more sessions, or any folder of timestamp-named wavs plus label CSVs (e.g. the
Kaggle data). The steps, in `dataset.prepare`:

1. **List clips.** Each clip's start time comes from its file name and its duration from the wav
   header, so 3 s / 10 s clips and 8 kHz / 48 kHz recordings can be mixed.
2. **Read labels.** CSVs are merged, sorted, and de-duplicated by time. `time_stamp` is accepted
   as an old name for `time`.
3. **Keep labels inside the recording period.**
4. **False-tip filter.** The Davis gauge logs a spurious 0.2 mm tip around 06:00 every day.
   Labels of exactly `value_mm` between `start` and `end` are dropped
   (`dataset.false_tip_filter`).
5. **Stitch windows** (`WindowStitcher`). For a label at time *t*, every clip overlapping
   `[t − window_sec, t)` is loaded (resampled to `audio.sampling_rate`), cut to the overlap, and
   concatenated in time order. Clips that only partly overlap contribute just the overlapping
   part. A small LRU cache avoids reloading clips that are shared by neighbouring windows.
6. **Coverage check.** A window with fewer than `seq_len` samples (missing clips) is skipped and
   counted in `skipped_insufficient_audio`.
7. **Save.** The last `seq_len` samples are saved as float32 `windows/<t>.npy`.

```
datasets/<name>/
  windows/<time>.npy     float32[seq_len]
  index.csv              time,file,target
  dataset.json           sampling_rate, seq_len, window_sec, sources, counts
```

Features are **not** precomputed. Raw windows are stored so the same dataset can be used with
any feature.

## 6. Features (`features.py`)

Every extractor returns `(feature, time)`, and a channel axis is added to give
`(feature, time, 1)`. Parameters come from `features.<name>` in the config and are passed to
librosa.

| Name | librosa call | Shape for 171 s @ 8 kHz |
|---|---|---|
| `stft` | `abs(librosa.stft(y))` (n_fft 2048, hop 512) | 1025 × 2672 |
| `mfcc` | `librosa.feature.mfcc(y, sr, n_mfcc=13)` | 13 × 2672 |
| `chroma` | `librosa.feature.chroma_stft(y, sr)` | 12 × 2672 |
| `logmel` | `power_to_db(melspectrogram(y, sr, n_mels=64, hop_length=1024), ref=1.0)` | 64 × 1336 |

`logmel` is the feature intended for the edge models. Its dB values are absolute, not relative to
the loudest frame, so overall loudness, which tracks rain intensity, is kept. The edge models
start with a BatchNormalization layer that learns the input scaling. The hop of 1024 halves the
number of frames, and with it most of the model compute.

The input shape of a model is derived from the feature by running it once on silence
(`feature_shape`), so changing `seq_len`, the sampling rate or feature parameters changes the model
input automatically.

To add a feature, write a function `f(audio, sr, **params) -> 2-D array`, register it in
`FEATURES`, and add an entry under `features:` in the config.

## 7. Models (`models.py`)

All models are regressors with one output (mm per window), trained with MSE loss and the Adam
optimizer (`train.learning_rate`). The two original models are kept as baselines. The goal of this
research is a **small model for a battery-powered IoT device**, and the other five models are
candidates for that.

| Model | Feature | Params | int8 TFLite | Model time* | Notes |
|---|---|---|---|---|---|
| `cnn_lstm` | stft | 810 k | 808 KB | 437 ms | Original model; needs ≈ 0.7 GB of activations per sample |
| `lstm` | mfcc | 22 k | 37 KB | 3 ms | Recurrent over 2672 steps |
| `ds_cnn` | logmel | 22 k | 36 KB | 2 ms | Conv only; int8 / TFLite Micro friendly |
| `ds_cnn_attn` | logmel | 22 k | 37 KB | 3 ms | `ds_cnn` with attention pooling over time |
| `tcn` | logmel | 34 k | 50 KB | 1 ms | Causal dilated Conv1D; can run on a stream |
| `crnn_small` | logmel | 24 k | 37 KB | 1 ms | Conv + GRU over real time steps |
| `segment_cnn` | logmel | 3 k | 89 KB | 0.5 ms | Shared CNN per ≈ 5 s segment, averaged |

\*Measured on the development PC with 1 thread and dynamic-range int8 quantisation, for 171 s
of audio. Computing the feature takes longer than any edge model (logmel ≈ 19 ms, STFT
≈ 28 ms, MFCC ≈ 38 ms on the same PC). Expect a Raspberry Pi to be about 5–20× slower. Use
`profile` on the device for real numbers.

### `cnn_lstm` — the original `seq_stft_enc3` model (≈ 810 k parameters)
```
Input 1025×2672×1
Conv2D 64 8×8 relu → MaxPool 8×8   → 127×333×64
Conv2D 32 4×4 relu → MaxPool 4×4   → 31×82×32
Conv2D 16 2×2 relu → MaxPool 2×2   → 15×40×16
Reshape (1, 9600) → LSTM 20 → Dense 32 → Dense 16 → Dense 1
```
* The layer order must not change, so that older `.hdf5` weight files (saved as full models
  by the notebook's `ModelCheckpoint`) still load with `load_weights`.
* It needs at least 127 × 127 inputs, so in practice it works only with `stft`. `build_model`
  raises an error for smaller inputs.
* The `Reshape (1, 9600)` gives the LSTM a single time step. In practice the LSTM therefore acts
  as a dense layer over the CNN features, not as a model over time.
* Memory: the first convolution output is about 1018 × 2665 × 64 floats (≈ 0.7 GB) per sample.
  Use batch size 1–2 on a 4 GB GPU.

### `lstm` — feature-agnostic baseline
```
Input F×T×1 → Reshape F×T → Permute → T×F → LSTM 64 → Dense 32 relu → Dense 1
```
It runs over the 2672 time frames and works with any feature: ≈ 22 k parameters with MFCC and
≈ 281 k with STFT.

### Edge models

All five edge models start with `BatchNormalization` on the input and use batch norm plus ReLU after
convolutions. Batch norm folds into the convolutions when exported to TFLite.

**`ds_cnn`**: a depthwise-separable CNN, the standard design for keyword spotting on
microcontrollers.
```
BN → Conv 3×3/2 64 → DS block /2 → 3 × DS block (64 ch) → GlobalAvgPool → Dropout 0.2 → Dense 1
DS block = DepthwiseConv 3×3 → BN → ReLU → Conv 1×1 → BN → ReLU
```

**`ds_cnn_attn`**: the same trunk. The feature map is averaged over frequency, a Dense(1) layer
scores each time step, and a softmax-weighted sum over time replaces global average pooling. The
model can then focus on the moments with drop impacts instead of averaging them with silence.

**`tcn`**: a temporal convolutional network. Mel bands act as channels:
```
(T, 64) → BN → Conv1D 1×1 32 → 5 residual blocks (dilation 1, 2, 4, 8, 16) → GlobalAvgPool1D → Dense 1
residual block = causal Conv1D k3 → BN → ReLU → causal Conv1D k3 → BN → add → ReLU
```
Its receptive field is about 125 frames (≈ 16 s). Because the convolutions are causal, a device can
process frames as they arrive and only keep a small history, instead of buffering 171 s of audio.

**`crnn_small`**: three conv blocks (16/32/32 channels) shrink the frequency axis 64 → 2 and the
time axis 4×. A GRU(32) then runs over the remaining ≈ 334 time steps. This is what `cnn_lstm`
was presumably meant to be. It exports to TFLite, but recurrent layers are harder to quantise fully
to int8 than convolutions.

**`segment_cnn`**: the time axis is split into 32 segments (≈ 5.3 s each). One tiny shared CNN
(Conv 16 → 2 DS blocks of 32 → Dense 16 → Dense 1) predicts each segment's intensity, and the
window estimate is the mean. This matches the physics (rainfall adds up over time). On a device,
each segment can be scored as soon as it is recorded and the device can sleep in between. Its
TFLite file (89 KB) is larger than its 3 k parameters suggest because of the segment-wise
(`TimeDistributed`) graph.

### Adding a model
Write `builder(input_shape) -> keras.Model` and register it in `MODELS`. It can then be used with
`--model` or in `benchmark.experiments`.

## 8. Training (`train`)

1. Load `index.csv` and `dataset.json`. `seq_len` and the sampling rate are taken from the
   dataset, not the config.
2. **Balance.** Keep all rainy windows and `ceil(zero_ratio × rainy)` randomly chosen dry windows
   (`train.zero_ratio`; `null` keeps all).
3. **Split.** Random split with `train.test_size` and `train.seed`. The same seed gives the same
   split, which is what makes benchmark rows comparable. The split is saved to `train.csv` and
   `test.csv`.
4. **Load data.** A Keras `Sequence` loads `.npy` windows and computes the feature per batch. The
   training set is shuffled every epoch.
5. **Fit.** `ModelCheckpoint` keeps the weights with the best `val_loss` (the test split doubles
   as the validation set, as in the original notebook). Per-epoch history goes to
   `history.csv` and `loss.png`.
6. **Evaluate.** The best weights are evaluated on the test split (skip with `--no-eval`).
7. **Profile.** The model is exported to `model.tflite` (batch 1, dynamic-range int8) and its
   parameter count, file size, model latency and feature latency are written to
   `efficiency.json` (skip with `--no-profile`; rerun with `profile --run R`, e.g. on the Pi).

```
runs/<time>_<feature>_<model>/
  run.json            feature, feature_params, model, seq_len, sampling_rate, input_shape,
                      dataset, train settings, best_epoch, best_val_loss
  model.weights.h5    best weights
  history.csv  loss.png
  train.csv  test.csv
  predictions.csv  metrics.json  scatter.png
  model.tflite  efficiency.json
```
`run.json` holds everything needed to rebuild the estimator, so `--run <dir>` is enough for
`infer`, `evaluate` and `collect --infer`.

**Caveat:** the random split mixes windows from the same storm into train and test, so test
scores are optimistic. To estimate generalisation, train on some sessions and run
`evaluate --run R --dataset <held-out sessions>`.

## 9. Inference (`estimator.RainfallEstimator`, `infer`)

`estimate(audio)` does the following:
1. Fits the audio to `seq_len`: keeps the most recent samples, or zero-pads short input at the
   start.
2. Computes the feature, then runs `model.predict`.
3. Clips negative outputs to 0 mm.

The estimator is created from a run folder (`--run`) or from a bare weight file (`--weights`, with
`infer.feature` / `infer.model` from the config) for older models.

* **Offline** (`infer --audio-dir`): clips are sorted by time and grouped into consecutive blocks
  of `window_sec / clip_sec` files (18). Each block is estimated and timestamped with the end of
  its last clip.
* **Live** (`infer --live`, `collect --infer`): an `AudioRecorder` window is estimated every
  `window_sec` and timestamped when the estimate is made.

Both write `time, rainfall_estimate`.

## 10. Evaluation (`evaluate`)

Metrics in `evaluate.regression_metrics`, computed on the clipped estimates:

| Metric | Meaning |
|---|---|
| `mae`, `rmse` | Error per 180 s window, in mm |
| `r2` | Coefficient of determination |
| `pearson`, `spearman` | Linear and rank correlation (NaN if either side is constant) |
| `mape_rain_pct` | MAPE over rainy windows only. Dry windows are excluded because their error would divide by zero. |
| `total_true_mm`, `total_pred_mm`, `total_error_pct` | Accumulated rainfall, which is what a rain gauge is ultimately judged on |

There are two modes:
* `--run R [--dataset D]`: predict the saved windows (the run's test split, or all of D).
* `--estimates E --labels L`: match each estimate to the nearest Davis label within
  `--tolerance` seconds (`merge_asof`) and score them. Use this to check offline or live inference
  against the gauge on real sessions.

## 11. Benchmarking (`benchmark`)

`benchmark.experiments` is a list of `{name, ...train overrides}`. Each experiment is trained
with the shared settings plus its overrides and the same seed, so every experiment gets the same
balanced split. It is then evaluated on its test split and profiled. Accuracy and efficiency
columns (`params`, `tflite_kb`, `tflite_ms`, `feature_ms`) are written to `summary.csv` and
`summary.md`, sorted by MAE, after **every** experiment, so a crash or Ctrl+C keeps what
finished. An experiment that raises an error (e.g. `cnn_lstm` on MFCC) is recorded in the
`error` column, and the others still run.

## 12. Configuration

There is one YAML file, `config/config.yaml`; another file can be given with `--config`. Values are
overridden with `--set section.key=value`, where the value is parsed as YAML (`train.epochs=5`,
`train.zero_ratio=null`, lists or dicts). Relative paths resolve against the repository root.

| Section | Used by |
|---|---|
| `paths` | Where sessions, datasets, runs and logs go |
| `audio` | Recording format; the sampling rate is also used to resample in `prepare` |
| `collect` | Session length, Davis pin, bucket size, noise threshold |
| `window_sec` | Label interval = inference window |
| `dataset` | `seq_len`, false-tip filter |
| `features` | Per-feature librosa parameters |
| `train` | Default feature/model and hyper-parameters, balancing, split |
| `infer` | Weights/feature/model used when no `--run` is given |
| `benchmark` | Experiment list |

## 13. Threads and shutdown

`collect` and `infer --live` use three threads:
* the main thread, which runs the session loop and the model;
* an `audio-recorder` thread, which reads from `arecord` (plus a helper that drains its
  stderr);
* a `davis` thread, which writes the labels.

SIGTERM is turned into `KeyboardInterrupt`, the same as Ctrl+C. The `finally` blocks then
terminate `arecord` and signal the Davis thread to stop, which removes its GPIO interrupt. That
thread is a daemon, so if the process exits first the GPIO cleanup may be skipped. This is
harmless, because the pin is set up again on the next start.

## 14. Testing

| Suite | Runs | Content |
|---|---|---|
| `test/unit` | Always | Config, audio buffering and PCM conversion, Davis counting (fake GPIO), window stitching and filters, features/models, metrics, CLI parsing |
| `test/integration` | Always | The full CLI on a synthetic session at 1 kHz: prepare → train → evaluate → infer → compare → benchmark |
| `test/hardware` | `pytest -m hardware` | The real microphone via `arecord` |

Tests force TensorFlow onto the CPU (`CUDA_VISIBLE_DEVICES=""` in `conftest.py`), so they don't
depend on the local CUDA setup.

## 15. Known limitations

* The random train/test split leaks within a storm (see §8). A session-based split would give a
  more honest score.
* `cnn_lstm` gives its LSTM a single time step (see §7), and its memory use limits the batch size
  on small GPUs.
* Raw STFT magnitudes are used without normalisation, and recording gain differs between
  microphones and enclosures, so models may not transfer between devices.
* Label alignment relies on the Pi's clock and on the Davis gauge writing at the end of each
  interval.
* Clips are concatenated even if there is a short gap between them (older recordings had gaps), so
  a window may be slightly shorter in real time than 180 s. The coverage check only guarantees
  `seq_len` samples.
