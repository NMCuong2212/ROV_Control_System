from ICM20602 import ICM20602
import time

def main():
    imu = ICM20602(spi_bus=1, spi_dev=3)
    imu.initialize()
    print("WHO_AM_I:", hex(imu.whoami()))

    try:
        while True:
            accel, gyro = imu.read_accel_gyro()
            ax, ay, az = [round(v, 3) for v in accel]
            gx, gy, gz = [round(v, 2) for v in gyro]
            pitch, roll = imu.compute_pitch_roll(ax, ay, az)

            print(f"Accel [g]: x={ax}, y={ay}, z={az} | Pitch: {round(pitch,2)}°, Roll: {round(roll,2)}°")
            print(f"Gyro  [dps]: x={gx}, y={gy}, z={gz}")
            time.sleep(0.1)  # ~20 Hz

    except KeyboardInterrupt:
        print("\n⛔ Dừng đọc dữ liệu IMU.")
    finally:
        imu.close()


if __name__ == "__main__":
    main()
