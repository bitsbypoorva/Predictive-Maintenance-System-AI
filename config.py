FS = 400            # sampling rate (Hz), must match firmware
WINDOW = 256        # samples per window (0.64 s)
STEP = 128          # hop size (50% overlap)
BAUD = 115200
LSB_PER_G = 256.0   # ADXL345 full-res sensitivity
CLASSES = {0: "normal", 1: "abnormal"}
MODEL_PATH = "models/rf_model.joblib"
