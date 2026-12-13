# Acoustic Rain Gauge
### R & D project by [ICFOSS](https://icfoss.in/)

## Introduction
Rainfall, also known as precipitation, is crucial for environmental stability. Accurate precipitation monitoring is vital for weather forecasting and creating early flood warning systems. In this project we have developed an acoustic rain gauge that estimates rainfall by using sound as input data.

<img src="https://raw.githubusercontent.com/cksajil/rainfall_monitor/gitlab/docs/images/experiment_setup.jpeg" alt="Experiment Setup" width="500"/>

**Figure 1:** Experiment setup

## Installation and Setup
The setup guide can be found [here](https://github.com/cksajil/rainfall_monitor/blob/gitlab/docs/rain_gauge_setup_guide.md).

## Live Data and Visualization

![grafana](https://raw.githubusercontent.com/cksajil/rainfall_monitor/gitlab/docs/images/data_visualisation.png)

### [Click here](http://117.223.185.200:3000/d/d6zIvsjIz/rain_pi_2?orgId=3&refresh=1m) to see live data from our acoustic rain gauge


## Components used
#### Data Acquisition Devices (DAQs)
1. [USB Mic, Jieli Technology UACDemoV1.0](https://www.amazon.in/USB-Microphone/s?k=USB+Microphone)
2. [Davis AeroCone 6466M Rain Gauge](https://www.amazon.de/-/en/Davis-AeroCone-6466M-Gauge-Sensor/dp/B08629NFVG) - The mechanical rain gauge used as a reference for comparing rainfall against acoustic readings.
#### Processing device
2. [Raspberry Pi](https://en.wikipedia.org/wiki/Raspberry_Pi) - Used as a DAQ device for high-resolution and high-sampling-rate audio recording.


## Data Collection

#### Data from USB Mic and Raspberry Pi
The USB mic captures audio files saved in WAV format with a fixed duration. The parameters for the audio files (e.g., sampling rate, sample duration, bit size, total recording time, etc.) can be set in the `config.yaml` file. The recorded audio files are analyzed for deep learning modeling.

The recorded WAV files are saved with a timestamp (`yyyy_mm_dd_hh_mm_ss_millisec.wav`) as shown below:

`2023_11_06_16_13_11_011224.wav`

#### Datasets Available on Kaggle
1. [Rain_Data_Master_2023](https://www.kaggle.com/datasets/sajilck/rain-data-master-2023) - Contains all audio recordings and rainfall data from the mechanical rain gauge collected so far. Note that files have different durations (10 sec and 3 sec) and sampling rates (48K & 8K).
2. [Rain_Data_Master_8K](https://www.kaggle.com/datasets/sajilck/rain-data-master-8k) - Contains a downsampled version of [Rain_Data_Master_2023](https://www.kaggle.com/datasets/sajilck/rain-data-master-2023) with a uniform sample rate of 8K.

## Usage
The device runs `main.py`, which is installed as a systemd service (`raingauge.service`) by `setup.sh`.

```bash
sudo systemctl start raingauge.service    # start
journalctl -u raingauge.service -f        # follow logs
python3 main.py                           # or run in the foreground
```

`main.py` records audio continuously and estimates rainfall from every 180 s window. Every `db_write_interval_min` it sends the estimate to InfluxDB or LoRaWAN, along with battery data. Rain is reported only if the moisture sensor shows the plate is wet and the estimate is at least `min_threshold`. The mode is set by `field_deployed` in `config/config.yaml`:
* `true`: field deployed. The device runs inference and reports results.
* `false`: training mode. The device also saves every 10 s clip to `data/`, logs Davis rain gauge labels to `logs/<session>/davis_label.csv` and estimates to `logs/estimated_rainfall.csv`, and stops after `record_hours`.

### Project layout
| Path | Purpose |
|------|---------|
| `main.py` | Main loop: recording, inference, reporting |
| `core/audio_rec.py` | Continuous `arecord` stream, clip saving, inference windows |
| `core/model.py` | CNN + LSTM STFT model (`RainfallEstimator`) |
| `core/mech_raingauge.py` | Davis tipping-bucket gauge on GPIO 13 (training labels) |
| `plugins/` | Battery monitor (UART), moisture sensor (ADS1115), rain sensor |
| `utils/connectivity.py` | InfluxDB / LoRaWAN (`lmic_rpi` `ttn-abp-send`) uplink |
| `config/config.yaml` | General settings |
| `config/cfg.json` | Per-device name, location and credentials. Put real keys in an untracked `config/cfg.local.json` |
| `notebooks/` | Dataset creation and model training (Kaggle) |
| `test/` | `pytest` runs unit and integration tests; `pytest -m hardware` runs tests on the Pi |

### Model training
1. `notebooks/data_preprocessing.py` pairs the recorded wav files with the Davis labels and balances the zero-rain samples.
2. `notebooks/data_postprocessing.ipynb` stitches the clips into 171 s sequences for each 3 minute label.
3. `notebooks/model_training_&_validation .ipynb` trains the STFT CNN + LSTM model. Copy the resulting `.hdf5` file to `model/` and set `infer_model_name`.

`test/other/inferencing.py` runs the model offline on a folder of recorded clips.

## Results

| Epochs | Model | Features | MAPE   | R²     | Correlation |
|--------|-------|----------|--------|--------|-------------|
| 25     | LSTM  | STFT     | 15.76% | 0.9683 | 0.9033      |
| 25     | LSTM  | Chroma   | 45.15% | 0.9700 | 0.1982      |
| 25     | LSTM  | MFCC     | 96.53% | 0.3418 | 0.4469      |

**Table 1:** Performance of LSTM model on various features

## Team Members
1. [Gopika T G](https://github.com/GopikaTG)
2. [Sajil C K](https://github.com/cksajil/)
3. [Manu Mohan M S](https://github.com/MMS731)
4. [Aiswarya Babu](https://github.com/aiswaryaaishh)
5. [Harikrishnan K P](https://github.com/harikrishnan-kp)

## License
This project is licensed under the MIT License - see the [LICENSE](https://raw.githubusercontent.com/cksajil/rainfall_monitor/gitlab/LICENSE) file for details.

## Contact Information

You can find us at:

**ICFOSS**<br>
Greenfield Stadium,<br>
Opposite University of Kerala Campus, Karyavattom,<br>
Thiruvananthapuram, Kerala 695581

For more information, visit our [website](https://icfoss.in/).
