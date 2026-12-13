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
2. Solar charge controller with UART output, for battery monitoring
3. RFM95 LoRa module, for LoRaWAN uplink
#### Processing device
2. [Raspberry Pi](https://en.wikipedia.org/wiki/Raspberry_Pi) - Used as a DAQ device for high-resolution and high-sampling-rate audio recording.


## Usage
This is the **deployment** branch. It contains only the code that runs on a field device: it estimates rainfall from audio and sends the result to InfluxDB or LoRaWAN. Data collection, the mechanical reference gauge and model training are on the `dev` branch.

The device runs `main.py`, which `setup.sh` installs as a systemd service (`raingauge.service`).

```bash
sudo systemctl start raingauge.service    # start
journalctl -u raingauge.service -f        # follow logs
python3 main.py                           # or run in the foreground
```

`main.py` records audio continuously and keeps it in memory only; no audio is saved. It estimates rainfall from every 180 s window. Every `db_write_interval_min` it sends the accumulated estimate to InfluxDB or LoRaWAN, along with the solar and battery readings. Totals below `min_threshold` are reported as 0 to suppress false positives.

### Project layout
| Path | Purpose |
|------|---------|
| `main.py` | Main loop: recording, inference, reporting |
| `core/audio_rec.py` | Continuous `arecord` stream split into inference windows |
| `core/model.py` | CNN + LSTM STFT model (`RainfallEstimator`) |
| `plugins/battery_monitor.py` | Solar charge controller readings over UART |
| `utils/connectivity.py` | InfluxDB / LoRaWAN (`lmic_rpi` `ttn-abp-send`) uplink |
| `config/config.yaml` | General settings |
| `config/cfg.json` | Device name, location and credentials. Put real keys in an untracked `config/cfg.local.json` |
| `test/` | `pytest` runs unit and integration tests; `pytest -m hardware` runs tests on the Pi |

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
