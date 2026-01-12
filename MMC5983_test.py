from MMC5983 import MMC5983
import time

# Khởi tạo cảm biến
mmc = MMC5983(cs_line=39, cs_other_line=42)
mmc.reset()
print("WHO_AM_I:", hex(mmc.whoami()))

# Đọc dữ liệu liên tục
try:
    while True:
        mag = mmc.read_magnetometer()
        if mag:
            print("Magnetometer [uT]:", mag)
            heading = mmc.calculate_heading(mag, pitch=0.0, roll=0.0)  # Thêm pitch/roll nếu có IMU
            print("Heading [deg]:", round(heading, 2))
        else:
            print("⚠️ Không có dữ liệu")
        time.sleep(0.5)  # đọc 10 Hz
except KeyboardInterrupt:
    print("⛔ Kết thúc.")
finally:
    mmc.close()
