"""
Optional sensor plugins.

Imports are lazy so that using one plugin does not require the hardware
libraries of the others (e.g. RPi.GPIO or Adafruit_ADS1x15 on a dev machine).
"""

__all__ = ["BatteryMonitor", "MoistureSensor", "RainSensor"]

_MODULES = {
    "BatteryMonitor": ".battery_monitor",
    "MoistureSensor": ".moisture_sensor",
    "RainSensor": ".rain_sensor",
}


def __getattr__(name):
    if name in _MODULES:
        from importlib import import_module

        return getattr(import_module(_MODULES[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
