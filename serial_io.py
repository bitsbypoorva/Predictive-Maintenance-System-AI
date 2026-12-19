import serial
import serial.tools.list_ports


def list_ports():
    return [(p.device, p.description) for p in serial.tools.list_ports.comports()]


def open_port(port, baud):
    try:
        ser = serial.Serial(port, baud, timeout=1)
    except serial.SerialException as e:
        found = ", ".join(d for d, _ in list_ports()) or "none found"
        raise SystemExit(f"Could not open {port}: {e}\nAvailable ports: {found}\n"
                         "Close the Arduino Serial Monitor/Plotter if it is open.")
    ser.reset_input_buffer()
    return ser


def read_sample(ser):
    """Return (x, y, z) in raw LSB, or None if the line is invalid."""
    line = ser.readline().decode("ascii", errors="ignore").strip()
    parts = line.split(",")
    if len(parts) != 3:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None
