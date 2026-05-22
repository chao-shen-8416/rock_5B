"""Bluetooth service package.

This package provides a small BLE client service intended to run on the Rock board.
It connects to one or more remote BLE GATT servers (e.g., two ART-PI boards),
exchanges UTF-8 text using configured UUIDs, and exposes a local IPC control
channel for other processes.

Run service (recommended):
  python3 -m bluetooth_service.service_main

IPC quick test (on the board):
  python3 -m bluetooth_service.btctl ping
  python3 -m bluetooth_service.btctl send "hello" --target ART-Pi2-IMU-L
  python3 -m bluetooth_service.btctl send "broadcast"
"""
