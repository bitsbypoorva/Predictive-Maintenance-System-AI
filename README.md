# Real-Time AI-Based Predictive Maintenance System

> **Status: work in progress.** The firmware, DSP pipeline, classifier and dashboard are implemented and tested on simulated signals. Hardware integration and results on real machine data are in progress.

Vibration-based condition monitoring using an **ADXL345 accelerometer** and an **Arduino Uno**. A **Random Forest** classifier labels the machine state as *normal* or *abnormal* in real time, shown on a live Matplotlib dashboard.

**Tech stack:** Arduino Uno, ADXL345, C++, Python, NumPy, SciPy, scikit-learn, Matplotlib, I2C, UART (Serial)

## How it works

```
ADXL345 --I2C--> Arduino Uno (C++, 400 Hz) --UART 115200--> Python
   -> sliding window (256 samples = 0.64 s, 50% overlap)
   -> DSP features (time + frequency domain, NumPy/SciPy)
   -> Random Forest (scikit-learn) -> live dashboard
```

1. **Firmware** (`firmware/`): detects the ADXL345 (I2C 0x53 or 0x1D), configures it, and streams `x,y,z` at a fixed 400 Hz. If the sensor is missing it prints a clear error.
2. **Data collection** (`src/collect_data.py`): records labelled recordings (normal / abnormal) to CSV with a short description of each condition.
3. **Feature extraction** (`src/features.py`): per window, for x, y, z and vector magnitude (gravity removed):
   - Time domain: RMS, standard deviation, peak, peak-to-peak, skewness, kurtosis, crest factor
   - Frequency domain (Welch PSD): dominant frequency, spectral centroid, spectral entropy, band energy ratios (0-50, 50-100, 100-150, 150-200 Hz)
   - 56 features per window in total
4. **Training** (`src/train.py`): Random Forest evaluated with cross-validation grouped by recording, so overlapping windows from one recording never appear in both train and test. Metrics and figures are written to `docs/` and into this README.
5. **Live monitoring** (`src/live_monitor.py`): classifies each new window, smooths the output with a 3-window majority vote, and plots the waveform, FFT spectrum and a Normal/Abnormal badge.

## Hardware

| ADXL345 pin | Arduino Uno |
|---|---|
| VCC | 3.3V (5V only if your breakout board has a regulator) |
| GND | GND |
| SDA | A4 |
| SCL | A5 |
| CS | VCC (selects I2C mode) |
| SDO | GND (I2C address 0x53) |

Mount the sensor rigidly on the machine (for example a fan or motor housing).

## Setup and usage

Run all commands from the repository root.

```bash
pip install -r requirements.txt
```

1. Upload `firmware/adxl345_stream/adxl345_stream.ino` with the Arduino IDE. The Serial Monitor (115200 baud) should show `READY` and then `x,y,z` lines. Close the Serial Monitor before using Python.
2. Check the hardware (sensor still on the table; expect about 400 Hz and about 1 g):
   ```bash
   python src/check_sensor.py --list
   python src/check_sensor.py --port COM3
   ```
3. Record data: several 60 s recordings per class. Use `--note` to describe the condition; it is saved with the data and shown in the results below.
   ```bash
   python src/collect_data.py --port COM3 --label normal   --seconds 60 --note "fan running, clean blades"
   python src/collect_data.py --port COM3 --label abnormal --seconds 60 --note "tape on one blade"
   ```
4. Train and evaluate (also updates the results section of this README):
   ```bash
   python src/train.py
   ```
5. Run live monitoring (press `d` in the window to save `docs/dashboard.png`, then run `python src/update_readme.py`):
   ```bash
   python src/live_monitor.py --port COM3              # live dashboard
   python src/live_monitor.py --port COM3 --no-plot    # console output only
   python src/live_monitor.py --demo                   # synthetic data, no hardware needed
   ```
6. Optional comparison plot of one normal and one abnormal recording:
   ```bash
   python src/plot_signal.py data/raw/normal_<id>.csv data/raw/abnormal_<id>.csv
   python src/update_readme.py
   ```

## Live dashboard

`live_monitor.py` opens a real-time dashboard with:
- a **Normal / Abnormal status badge** (green / red, smoothed over the last 3 windows) and the P(abnormal) history,
- the **live time-domain waveform** (x, y, z, gravity removed, last 4 s),
- the **FFT spectrum** (x/y/z combined) with the dominant frequency marked.

Serial reading runs in a background thread so the plots stay smooth. The footer shows the measured sample rate, which should stay close to 400 Hz. `--demo` replays a synthetic signal to try the interface without hardware; its status is not meaningful.

## Fault simulation

Abnormal data is produced by inducing a fault on the machine under test while recording. Examples that work on a desk fan or small motor:

- **Imbalance:** attach a small piece of tape or a coin to one blade.
- **Looseness:** loosen one mounting screw of the base or sensor bracket.
- **Obstruction or wear:** partly block the airflow or add friction on the shaft.

Describe each recording with `--note` when collecting; the conditions that were actually recorded are listed under Results.

## Results

<!-- RESULTS:START -->
_Results are generated by `python src/train.py` from the recordings in `data/raw/`._
<!-- RESULTS:END -->

## Gallery

<!-- GALLERY:START -->
_Screenshots appear here once they are added to `docs/`._
<!-- GALLERY:END -->

## Project structure

```
firmware/adxl345_stream/   Arduino sketch (I2C read, UART stream)
src/                       collect_data, features, train, live_monitor, check_sensor, plot_signal, update_readme
data/raw/                  Recorded CSV files (+ JSON notes)
models/                    Trained model
docs/                      Generated figures and results
```

## Limitations and future work

- Faults are simulated on a small rig, so results may not transfer to other machines or mounting positions.
- Binary classification only. Extending to specific fault types (imbalance, looseness, bearing) is future work.
- Possible extensions: anomaly detection trained on normal data only, edge deployment on a Raspberry Pi, logging and alerts.

## License

MIT. See `LICENSE`.
