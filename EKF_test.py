import time
import numpy as np
import math
from EKF_ICM import EKF_ICM

def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-6 else v

def quaternion_to_euler_ned(q):
    """Chuyển quaternion -> Euler NED (rad)"""
    w, x, y, z = q
    # Roll (x-axis)
    roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    # Pitch (y-axis)
    pitch = math.asin(2*(w*y - z*x))
    # Yaw (z-axis)
    yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw

def main():
    icm = EKF_ICM(spi_bus=0, spi_dev=3)
    icm.initialize()
    icm.calibrate_gyro()
    icm.calibrate_mag()
    icm.ekf_filter.mag = True
    icm.ekf_filter.frequency = 1000

    icm2 = EKF_ICM(spi_bus=0, spi_dev=3)
    icm2.initialize()
    icm2.calibrate_gyro()
    icm2.ekf_filter.frequency = 1000

    print("✅ IMU initialized")
    print("WHO_AM_I:", hex(icm.whoami()))

    icm_q = np.array([1.0, 0.0, 0.0, 0.0])
    icm_q2 = np.array([1.0, 0.0, 0.0, 0.0])
    last_icm_time = time.perf_counter()

    while True:
        accel, gyro = icm.read_accel_gyro()
        mag = icm.read_mag()
        ax, ay, az = accel
        gx, gy, gz = gyro
        mx, my, mz = mag


        acc_data = np.array([ay, ax, -az], dtype=np.float64)
        gyr_data = np.array([gy, gx, -gz], dtype=np.float64)
        mag_data = np.array([my, mx, -mz], dtype=np.float64)

        acc_data = normalize(acc_data)
        mag_data = normalize(mag_data)

        #pitch_spi,roll_spi = icm.compute_pitch_roll(ax,ay,az)
        #print(f"Pitch_spi: {math.degrees(pitch_spi):6.2f}   | "
        #          f"Roll_spi: {math.degrees(roll_spi):6.2f}   | ")

        now = time.perf_counter()
        dt = now - last_icm_time
        last_icm_time = now
        icm.ekf_filter.Dt = dt

        try:
            icm_q = icm.ekf_filter.update(
                q=icm_q,
                gyr=gyr_data,
                acc=acc_data,
                mag=mag_data   #mag có vấn đè??
            )
        except Exception as e:
            print(f"⚠️ EKF update error: {e}")
            continue

        try:
            icm_q2 = icm2.ekf_filter.update(
                q=icm_q2,
                gyr=gyr_data,
                acc=acc_data
            )
        except Exception as e:
            print(f"flase icm2: {e}")
            continue

        if icm_q is not None:
            pitch, roll, yaw = icm.quaternion_to_euler_NED(icm_q)
            pitch2, roll2, yaw_temp = icm2.quaternion_to_euler_NED(icm_q2)
            print(f"Pitch: {math.degrees(pitch2):6.2f}° | "
                  f"Roll: {math.degrees(roll2):6.2f}° | "
                  f"Yaw: {math.degrees(yaw):6.2f}°")
        else:
            print("⚠️ EKF update failed")

        print(f"Accel [m/s²]: x={ax:6.3f} y={ay:6.3f} z={az:6.3f}")
        print(f"Gyro  [rad/s]: x={gx:6.3f} y={gy:6.3f} z={gz:6.3f}")
        print(f"Mag   [nT]: x={mx:6.1f} y={my:6.1f} z={mz:6.1f}")
        print("-" * 60)

if __name__ == "__main__":
    main()