#!/usr/bin/env python3
import time
import smbus2 as smbus

class SHT20:
    # Default I2C address for SHT20
    ADDR = 0x40

    # Commands (no-hold master mode)
    CMD_TRIG_T_NOHOLD = 0xF3
    CMD_TRIG_RH_NOHOLD = 0xF5
    CMD_SOFT_RESET = 0xFE

    def __init__(self, bus=3, address=ADDR):
        self.addr = address
        self.bus = smbus.SMBus(bus)

    def reset(self):
        self.bus.write_byte(self.addr, self.CMD_SOFT_RESET)
        time.sleep(0.02)

    def _read_measurement(self, cmd, wait_s):
        """
        Send measure command then read 2 data bytes + 1 CRC byte.
        We ignore CRC for minimal code.
        """
        self.bus.write_byte(self.addr, cmd)
        time.sleep(wait_s)
        data = self.bus.read_i2c_block_data(self.addr, 0x00, 3)
        raw = (data[0] << 8) | data[1]
        raw &= 0xFFFC  # clear status bits [1:0]
        return raw

    def read_temperature_c(self):
        # typical max conversion time ~85ms (14-bit). Use a bit margin.
        raw = self._read_measurement(self.CMD_TRIG_T_NOHOLD, wait_s=0.09)
        # T = -46.85 + 175.72 * raw / 2^16
        return -46.85 + (175.72 * raw / 65536.0)

    def read_humidity_rh(self):
        # typical max conversion time ~29ms (12-bit). Use a bit margin.
        raw = self._read_measurement(self.CMD_TRIG_RH_NOHOLD, wait_s=0.04)
        # RH = -6 + 125 * raw / 2^16
        rh = -6.0 + (125.0 * raw / 65536.0)
        # clamp to [0,100]
        if rh < 0: rh = 0.0
        if rh > 100: rh = 100.0
        return rh


if __name__ == "__main__":
    sensor = SHT20(bus=3)  # <-- I2C3 như bạn yêu cầu
    sensor.reset()

    while True:
        t = sensor.read_temperature_c()
        h = sensor.read_humidity_rh()
        print(f"Temp = {t:5.2f} °C | Humidity = {h:5.2f} %RH")
        time.sleep(0.5)
