import logging
import struct
import time

import serial

logger = logging.getLogger(__name__)


class BatteryMonitor:
    """
    Reads solar charge controller frames over UART.

    Frame: ``21 | solar_V | battery_V | solar_I | battery_I | 75``, one
    unsigned byte each, values in tenths (e.g. 120 -> 12.0).
    """

    START_MARKER = 21
    END_MARKER = 75
    # Give up looking for a marker after this many bytes so a silent or
    # disconnected controller cannot block the caller forever.
    MAX_SEARCH_BYTES = 64

    def __init__(self, port="/dev/ttyS0", baudrate=9600):
        self.ser = self.setup_serial_connection(port, baudrate)

    def setup_serial_connection(self, port, baudrate, timeout=1):
        try:
            return serial.Serial(port, baudrate=baudrate, timeout=timeout)
        except serial.SerialException as e:
            logger.error("Error setting up serial connection: %s", e)
            raise

    def read_uint8(self):
        try:
            byte = self.ser.read(1)
            if byte:
                return struct.unpack("B", byte)[0]  # unsigned 8-bit integer
            return None
        except Exception as e:
            logger.error("Error reading from serial: %s", e)
            return None

    def process_data(self, values):
        if len(values) == 4:
            solar_v = values[0] / 10.0
            battery_v = values[1] / 10.0
            solar_i = values[2] / 10.0
            battery_charging_i = values[3] / 10.0
            return solar_v, battery_v, solar_i, battery_charging_i
        logger.warning("Unexpected number of values: %d", len(values))
        return None, None, None, None

    def _wait_for(self, marker) -> bool:
        for _ in range(self.MAX_SEARCH_BYTES):
            if self.read_uint8() == marker:
                return True
        return False

    def get_dataframe(self):
        """
        Read one frame and return (solar_V, battery_V, solar_I, battery_I),
        or four ``None`` values if no valid frame was received.
        """
        if not self._wait_for(self.START_MARKER):
            logger.warning("No battery monitor start marker received")
            return None, None, None, None

        values = []
        for _ in range(4):
            value = self.read_uint8()
            if value is not None:
                values.append(value)

        if not self._wait_for(self.END_MARKER):
            logger.warning("No battery monitor end marker received")
            return None, None, None, None

        return self.process_data(values)


if __name__ == "__main__":
    battery_monitor = BatteryMonitor()

    while True:
        solar_v, battery_v, solar_i, battery_charging_i = battery_monitor.get_dataframe()

        if solar_v is not None:
            print(f"Solar Voltage: {solar_v:.1f} V")
            print(f"Battery Voltage: {battery_v:.1f} V")
            print(f"Solar Current: {solar_i:.1f} A")
            print(f"Battery charging Current: {battery_charging_i:.1f} A")
        else:
            print("No valid data received.")

        time.sleep(1)
