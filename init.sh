#!/bin/bash

ifconfig eth0 192.168.80.85
stty -F /dev/ttyHS4 57600 raw -echo -ixon -ixoff -crtscts -icrnl -inlcr -opost
#python mjpeg_server.py &
#python rov_controller_pid.py
