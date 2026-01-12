from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2

import time
import random
import socket
import threading
import serial
import numpy as np

import sys
import termios
import tty
import select
import math
import re
import ms5837

from pca9685 import PCA9685

Kp, Ki, Kd = 2.0, 1.0, 0.5
Kpz, Kiz, Kdz = 3.0, 1.0, 0.5

hold_heading = False
hold_depth = False
exit_flag = False

latest_pitch = 0.0
latest_yaw = 0.0
latest_roll = 0.0
latest_depth = 0.0

desired_yaw = 0.0
desired_depth = 0.0

integral = 0.0
last_error = 0.0
integral_z = 0.0
last_error_z = 0.0

prev_x = 0
prev_y = 0
prev_z = 0
prev_r = 0

manual_vector = np.array([0.0, 0.0, 0.0, 0.0])

# === BẮT ĐẦU: Cấu hình điều khiển bàn phím ===
KEYBOARD_ENABLED = True
INCREMENT = 0.1        # bước tăng/giảm cho mỗi lần bấm
INCREMENT_YAW = 0.1
INCREMENT_Z = 0.1
DECAY = 0.0            # 0.0 = giữ nguyên sau khi nhấn; >0 để tự giảm dần (friction)
# === KẾT THÚC: Cấu hình điều khiển bàn phím ===

tune_heading = False
tune_depth = False
tune_log = []
tune_start_time = 0
tune_output_axis = 3

#BEGIN THRUSTER CONTROLLER
thruster_controller = PCA9685(1, use_extclk=True) 
# Mixing matrix 6x4
SQRT2_2 = 0.7071
mixing_matrix = np.array([
    [ 1, -1,  0, -SQRT2_2],   # T1: forward-right (CW)
    [ 1,  1,  0, +SQRT2_2],   # T2: forward-left  (CW)
    [-1, -1,  0, +SQRT2_2],   # T3: rear-right    (CCW)
    [-1,  1,  0, -SQRT2_2],   # T4: rear-left     (CCW)
    [ 0,  0,  1,        0],   # T5: vertical-right (CW)
    [ 0,  0,  1,        0],   # T6: vertical-left  (CCW)
])
THRUSTER_MAP = [7-1, 2-1, 3-1, 4-1, 5-1, 6-1]
ESC_GAIN = 0.5
ESC_MAX_POWER = 400
ESC_NEUTRAL = 1500
#END THRUSTER CONTROLLER

masterin = None
addr = None
masterout_hbt = None
masterout_sta = None
masterout_pos = None
masterout_imu = None
masterout_att = None

last_time = time.time()

def imu_reader():
    global latest_yaw, exit_flag, latest_pitch, latest_roll
    try:
        ser = serial.Serial('/dev/ttyS0', 57600, timeout=1)
        print("✅ IMU connected on /dev/ttyS0")
    except Exception as e:
        print("❌ IMU connection failed:", e)
        exit_flag = True
        return

    buffer = ""
    while not exit_flag:
        try:
            if ser.in_waiting > 0:
                data = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
                buffer += data
                lines = buffer.split('\n')
                buffer = lines[-1]
                for line in reversed(lines[:-1]):
                    if line.startswith("#YPR="):
                        match = re.match(r"#YPR=([-0-9.]+),([-0-9.]+),([-0-9.]+)", line.strip())
                        if match:
                            yaw_deg = float(match.group(1)); latest_yaw = math.radians(yaw_deg)
                            pitch_deg = float(match.group(2)); latest_pitch = math.radians(pitch_deg)
                            roll_deg = float(match.group(3)); latest_roll = math.radians(roll_deg)
                            break
        except:
            continue

def depth_reader():
    global latest_depth, exit_flag
    try:
        #Cảm biến độ sâu tại I2C6
        sensor = ms5837.MS5837_30BA(bus=3)
        if not sensor.init():
            print("❌ Failed to initialize MS5837 sensor")
            exit_flag = True
            return
        sensor.setFluidDensity(ms5837.DENSITY_FRESHWATER)  # freshwater
        print("✅ Depth sensor initialized (MS5837-30BA)")
    except Exception as e:
        print("❌ Depth sensor error:", e)
        exit_flag = True
        return

    while not exit_flag:
        try:
            if sensor.read():
                latest_depth = sensor.depth()
                # print("Depth: ", latest_depth)
            time.sleep(0.05)
        except:
            continue

def send_thrust_pwm(thrusts):
    # print("Send thrust")
    for i, t in enumerate(thrusts):
        power = int(np.clip(t, -1, 1) * ESC_GAIN * ESC_MAX_POWER) + ESC_NEUTRAL
        thruster_controller.channel_set_pwm(THRUSTER_MAP[i], power)
        # print(THRUSTER_MAP[i], power)

def control_loop():
    global prev_x, prev_y, prev_z, prev_r
    masterin = mavutil.mavlink_connection('udpin:0.0.0.0:16001')
    while not exit_flag:
        msg = masterin.recv_match(blocking=True)
        if msg is not None and msg.get_type() != 'BAD_DATA':
            if msg.get_type() == 'HEARTBEAT':
                print("Received heartbeat from GCS")
            elif msg.get_type() == 'MANUAL_CONTROL':
                # Ghi đè vector tay từ GCS
                control_thruster(msg.y/1000.0, msg.x/1000.0, msg.z/1000.0, msg.r/1000.0)
            elif msg.get_type() == 'SET_MODE':
                process_command(msg.custom_mode)
            else:
                print("Unknown message type: " + msg.get_type())
        elif msg is None:
            time.sleep(0.02)

def process_command(button_code):
    global hold_heading, hold_depth, latest_yaw, latest_depth, desired_yaw, desired_depth
    global integral, last_error, integral_z, last_error_z
    if (button_code == 4):      # X - depth hold
        desired_depth = latest_depth
        hold_depth = True
        integral_z = last_error_z = 0.0
        print(f"🔒 Hold depth at {desired_depth:.2f} m")
    elif (button_code == 2):    # B - manual
        hold_heading = False
        hold_depth = False
        integral = last_error = integral_z = last_error_z = 0.0
        print(f"🔓 Manual mode")
    elif (button_code == 1):    # Y - heading hold
        desired_yaw = latest_yaw
        hold_heading = True
        integral = last_error = 0.0
        print(f"🔒 Hold heading at {math.degrees(desired_yaw):.1f}°")
    # elif (button_code == 8):  # A - ...

def init_thruster():
    thruster_controller.set_pwm_frequency(50)
    thruster_controller.output_enable()
    # arm all ESCs
    send_thrust_pwm([0]*6)

def control_thruster(forward, lateral, ascend, yaw):
    global hold_heading, hold_depth, latest_yaw, latest_depth, desired_yaw, desired_depth
    global integral, last_error, integral_z, last_error_z, last_time, manual_vector

    now = time.time()
    dt = now - last_time
    last_time = now

    manual_vector[0] = np.clip(forward, -1.0, 1.0)
    manual_vector[1] = np.clip(lateral, -1.0, 1.0)
    manual_vector[2] = np.clip(ascend, -1.0, 1.0)
    manual_vector[3] = np.clip(yaw, -1.0, 1.0)

    control_vector = manual_vector.copy()

    if hold_heading:
        error = math.atan2(math.sin(desired_yaw - latest_yaw), math.cos(desired_yaw - latest_yaw))
        if dt > 0:
            integral += error * dt
            derivative = (error - last_error) / dt
        else:
            derivative = 0.0
        last_error = error
        control_vector[3] = Kp * error + Ki * integral + Kd * derivative

    if hold_depth:
        error_z = desired_depth - latest_depth
        if dt > 0:
            integral_z += error_z * dt
            derivative_z = (error_z - last_error_z) / dt
        else:
            derivative_z = 0.0
        last_error_z = error_z
        control_vector[2] = -(Kpz * error_z + Kiz * integral_z + Kdz * derivative_z)

    thrusts = mixing_matrix @ control_vector
    send_thrust_pwm(thrusts)

    mode_str = []
    if hold_heading: mode_str.append("HEAD")
    if hold_depth: mode_str.append("DEPTH")
    print(f"Yaw {math.degrees(latest_yaw):.1f}/{math.degrees(desired_yaw):.1f}°, "
          f"Depth {latest_depth:.2f}/{desired_depth:.2f} m | "
          f"Mode: {('+'.join(mode_str) if mode_str else 'MANUAL')} | "
          f"Vec: {control_vector.round(2)}")

def ping_server():
    global addr, masterout_hbt, masterout_sta, masterout_pos, masterout_imu, masterout_att
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(('0.0.0.0',15000))
    while not exit_flag:
        data, client = sock.recvfrom(1024)
        addr = client[0]
        if (masterout_hbt != None):
            masterout_hbt.close()
            masterout_sta.close()
            masterout_pos.close()
            masterout_imu.close()
            masterout_att.close()

        masterout_hbt = mavutil.mavlink_connection('udpout:' + addr + ':16001') 
        masterout_sta = mavutil.mavlink_connection('udpout:' + addr + ':16002')
        masterout_pos = mavutil.mavlink_connection('udpout:' + addr + ':16003')
        masterout_imu = mavutil.mavlink_connection('udpout:' + addr + ':16004')
        masterout_att = mavutil.mavlink_connection('udpout:' + addr + ':16005')
        print("Connected to client at:", addr)

def send_heartbeat():
    try:
        hbt_msg = mavlink2.MAVLink_heartbeat_message(
            type=mavlink2.MAV_TYPE_GENERIC,
            autopilot=mavlink2.MAV_AUTOPILOT_GENERIC,
            base_mode=0,
            custom_mode=0,
            system_status=mavlink2.MAV_STATE_ACTIVE,
            mavlink_version=3
        )
        masterout_hbt.mav.send(hbt_msg)
    except Exception as e:
        print("Error sending heartbeat:", e)

def send_sys_status():
    try:
        sys_status_msg = mavlink2.MAVLink_sys_status_message(
            onboard_control_sensors_present=1,
            onboard_control_sensors_enabled=1,
            onboard_control_sensors_health=1,
            load=500,
            voltage_battery=12000,
            current_battery=150,
            battery_remaining=90,
            drop_rate_comm=0,
            errors_comm=0,
            errors_count1=0,
            errors_count2=0,
            errors_count3=0,
            errors_count4=0
        )
        masterout_sta.mav.send(sys_status_msg)
    except Exception as e:
        print("Error sending sys status:", e)

def send_global_position():
    try:
        global_position_msg = mavlink2.MAVLink_global_position_int_message(
            time_boot_ms=int((time.time() - start_time) * 1000),
            lat=int(21.0285 * 1e7),
            lon=int(105.8542 * 1e7),
            alt=int(5.0 * 1000),
            relative_alt=int(5.0 * 1000),
            vx=0, vy=0, vz=0, hdg=0
        )
        masterout_pos.mav.send(global_position_msg)
    except Exception as e:
        print("Error sending global position:", e)

def send_attitude():
    try:
        attitude_msg = mavlink2.MAVLink_attitude_message(
            time_boot_ms=int((time.time() - start_time) * 1000),
            roll=latest_roll, pitch=latest_pitch, yaw=latest_yaw,
            rollspeed=0, pitchspeed=0, yawspeed=latest_depth
        )
        masterout_att.mav.send(attitude_msg)
    except Exception as e:
        print("Error sending attitude data:", e)

# ======================
# BẮT ĐẦU: BÀN PHÍM
# ======================
def _stdin_ready(timeout=0.0):
    return select.select([sys.stdin], [], [], timeout)[0]

def _clamp(v): return float(np.clip(v, -1.0, 1.0))

def keyboard_loop():
    """
    Điều khiển trực tiếp bằng bàn phím (WASD, I/K, J/L).
    Space = dừng; H = giữ hướng; Z = giữ độ sâu; B = manual; Q = thoát.
    """
    global manual_vector, exit_flag, hold_heading, hold_depth, desired_yaw, desired_depth
    global integral, last_error, integral_z, last_error_z

    if not sys.stdin.isatty():
        print("⚠️  Không ở trong TTY; bỏ qua điều khiển bàn phím.")
        return

    old_settings = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    print(
        "\n🎹 Bàn phím bật: W/S tiến-lùi, A/D trái-phải, I/K lên-xuống, J/L quay, "
        "Space dừng, H giữ hướng, Z giữ độ sâu, B manual, Q thoát.\n"
    )
    try:
        while not exit_flag:
            if _stdin_ready(0.02):
                ch = sys.stdin.read(1)
                if not ch:
                    continue
                c = ch.lower()

                f, l, z, r = manual_vector.tolist()

                if c == 'w': f = _clamp(f + INCREMENT)
                elif c == 's': f = _clamp(f - INCREMENT)
                elif c == 'd': l = _clamp(l + INCREMENT)
                elif c == 'a': l = _clamp(l - INCREMENT)
                elif c == 'i': z = _clamp(z + INCREMENT_Z)
                elif c == 'k': z = _clamp(z - INCREMENT_Z)
                elif c == 'l': r = _clamp(r + INCREMENT_YAW)
                elif c == 'j': r = _clamp(r - INCREMENT_YAW)
                elif c == ' ': f = l = z = r = 0.0
                elif c == 'h':
                    desired_yaw = latest_yaw
                    hold_heading = True
                    integral = last_error = 0.0
                    print(f"🔒 Hold heading at {math.degrees(desired_yaw):.1f}°")
                elif c == 'z':
                    desired_depth = latest_depth
                    hold_depth = True
                    integral_z = last_error_z = 0.0
                    print(f"🔒 Hold depth at {desired_depth:.2f} m")
                elif c == 'b':
                    hold_heading = False
                    hold_depth = False
                    integral = last_error = integral_z = last_error_z = 0.0
                    print("🔓 Manual mode")
                elif c == 'q':
                    print("👋 Quit requested")
                    exit_flag = True
                    break

                manual_vector[:] = [f, l, z, r]
                # Gọi điều khiển ngay để có độ trễ thấp
                control_thruster(f, l, z, r)
            else:
                # Tùy chọn: ma sát để tự giảm dần khi không bấm phím
                if DECAY > 0.0:
                    manual_vector[:] = [v * (1.0 - DECAY) for v in manual_vector]
                    control_thruster(*manual_vector.tolist())
                time.sleep(0.01)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        # về 0 khi thoát từ bàn phím
        send_thrust_pwm([0]*6)
# ======================
# KẾT THÚC: BÀN PHÍM
# ======================

start_time = time.time()

# threading.Thread(target=imu_reader, daemon=True).start()
# threading.Thread(target=depth_reader, daemon=True).start()

# init the thruster controller
init_thruster()

ping_thread = threading.Thread(target=ping_server, daemon=True)
ping_thread.start()

control_thread = threading.Thread(target=control_loop, daemon=True)
control_thread.start()

# Bật luồng bàn phím nếu muốn
if KEYBOARD_ENABLED:
    kb_thread = threading.Thread(target=keyboard_loop, daemon=True)
    kb_thread.start()

try:
    while not exit_flag:
        if (masterout_hbt != None):
            send_heartbeat()
            send_sys_status()
            send_global_position()
            send_attitude()
        time.sleep(0.1)  # Send messages every 100 ms
finally:
    send_thrust_pwm([0]*6)
