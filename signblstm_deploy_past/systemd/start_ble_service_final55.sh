#!/usr/bin/env bash
set -u

if [ -e /boot/disable-signblstm ]; then
  echo "[signblstm-ble-final55] disabled by /boot/disable-signblstm"
  exit 0
fi

cd /home/rock/signblstm_deploy_past || exit 1

rm -f /run/bluetooth_service.sock /run/bluetooth_service.lock

hciconfig hci0 up || true
hciconfig hci1 up || true

exec /usr/bin/python3 -u /home/rock/signblstm_deploy_past/run_ble_service_final55.py
