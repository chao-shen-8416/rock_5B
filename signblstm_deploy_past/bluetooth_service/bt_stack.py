from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional


_LOG = logging.getLogger(__name__)


try:
    from bleak import BleakClient, BleakScanner
except Exception:  # pragma: no cover
    BleakClient = None  # type: ignore
    BleakScanner = None  # type: ignore


NotifyCallback = Callable[[bytes], Awaitable[None]]


@dataclass
class BleGattConfig:
    service_uuid: str
    tx_char_uuid: str
    rx_char_uuid: str
    write_with_response: bool = True


class BleStack:
    """BLE client wrapper (BlueZ via bleak on Linux)."""

    def __init__(
        self,
        target_name: str,
        target_address: str,
        scan_timeout_s: float,
        connect_timeout_s: float,
        gatt: BleGattConfig,
        adapter: str = "hci0",
    ) -> None:
        if BleakClient is None or BleakScanner is None:
            raise RuntimeError(
                "Missing dependency 'bleak'. Install on the board: pip3 install bleak"
            )

        self._target_name = target_name
        self._target_address = target_address
        self._scan_timeout_s = scan_timeout_s
        self._connect_timeout_s = connect_timeout_s
        self._gatt = gatt
        self._adapter = adapter

        self._client: Optional[BleakClient] = None
        self._connected_evt = asyncio.Event()
        self._disconnect_evt = asyncio.Event()
        self._notify_cb: Optional[NotifyCallback] = None

    def set_notify_callback(self, cb: NotifyCallback) -> None:
        self._notify_cb = cb

    @property
    def is_connected(self) -> bool:
        return bool(self._client and self._client.is_connected)

    @property
    def can_send(self) -> bool:
        return bool(self._gatt.tx_char_uuid and self._gatt.tx_char_uuid.strip())

    async def connect(self) -> None:
        device = await self._scan_for_device()

        _LOG.info(
            "[%s/%s] connecting to BLE device: name=%s address=%s",
            self._target_name,
            self._adapter,
            getattr(device, "name", None),
            getattr(device, "address", None),
        )

        self._disconnect_evt.clear()
        self._connected_evt.clear()

        # Pass BLEDevice (not raw MAC string) so BlueZ uses the already-cached
        # device object on the correct adapter, avoiding "Device ... was not found"
        # errors in multi-adapter setups.  The adapter= kwarg is kept for bleak
        # versions that honour it alongside a BLEDevice; versions that ignore it
        # when a BLEDevice is supplied will silently use the device's own path.
        client = BleakClient(device, adapter=self._adapter, disconnected_callback=self._on_disconnected)
        self._client = client

        try:
            await asyncio.wait_for(client.connect(), timeout=self._connect_timeout_s)
        except Exception:
            self._client = None
            raise

        self._connected_evt.set()
        _LOG.info("[%s/%s] BLE connected", self._target_name, self._adapter)

        if self._gatt.rx_char_uuid:
            await client.start_notify(self._gatt.rx_char_uuid, self._on_notify)
            _LOG.info("[%s/%s] notify enabled: %s", self._target_name, self._adapter, self._gatt.rx_char_uuid)

    async def disconnect(self) -> None:
        if not self._client:
            return
        try:
            if self._gatt.rx_char_uuid and self._client.is_connected:
                try:
                    await self._client.stop_notify(self._gatt.rx_char_uuid)
                except Exception:
                    pass
            await self._client.disconnect()
        finally:
            self._client = None
            self._connected_evt.clear()

    async def ensure_connected(self) -> None:
        if self.is_connected:
            return
        await self.connect()

    async def send(self, data: bytes) -> None:
        if not self._client or not self._client.is_connected:
            raise RuntimeError("BLE not connected")
        if not self.can_send:
            raise RuntimeError("TX characteristic UUID not configured for this target")
        await self._client.write_gatt_char(
            self._gatt.tx_char_uuid,
            data,
            response=self._gatt.write_with_response,
        )

    async def wait_disconnected(self) -> None:
        await self._disconnect_evt.wait()

    def _on_disconnected(self, _client: BleakClient) -> None:   
        _LOG.warning("[%s/%s] BLE disconnected", self._target_name, self._adapter)
        self._disconnect_evt.set()
        self._connected_evt.clear()

    def _on_notify(self, _char_handle: int, data: bytearray) -> None:
        try:
            text = data.decode("utf-8")
            _LOG.info("[%s/%s] 解码后数据: %s", self._target_name, self._adapter, text)
        except Exception as e:
            _LOG.warning("[%s/%s] 数据解码/解析失败: %s", self._target_name, self._adapter, e)

        if not self._notify_cb:
            return
        # Run notify handler in the event loop.
        asyncio.create_task(self._notify_cb(bytes(data)))

    async def _scan_for_device(self):  # -> BLEDevice
        """Scan on self._adapter and return the matching BLEDevice.

        Matching priority:
        1. Address match (case-insensitive) when self._target_address is set.
        2. Name match (stripped) as fallback for random-address devices.

        Raises RuntimeError if the device is not found within the scan timeout.
        """
        target_addr = self._target_address.strip().upper()
        target_name = self._target_name.strip()

        if not target_addr and not target_name:
            raise ValueError("target_address and target_name are both empty")

        _LOG.info(
            "[%s/%s] scanning for BLE device: address=%r name=%r timeout=%.1fs",
            self._target_name,
            self._adapter,
            self._target_address,
            self._target_name,
            self._scan_timeout_s,
        )

        try:
            devices = await BleakScanner.discover(
                timeout=self._scan_timeout_s,
                adapter=self._adapter,
            )
        except TypeError:
            # Older bleak versions may not accept adapter= in BleakScanner.discover();
            # fall back to instantiating BleakScanner with adapter= in the constructor.
            scanner = BleakScanner(adapter=self._adapter)
            devices = await scanner.discover(timeout=self._scan_timeout_s)

        address_match = None
        name_match = None

        for d in devices:
            dev_addr = (getattr(d, "address", "") or "").upper()
            dev_name = (getattr(d, "name", "") or "").strip()

            if target_addr and dev_addr == target_addr:
                address_match = d
                break

            if target_name and dev_name == target_name and name_match is None:
                name_match = d

        device = address_match or name_match
        if device is not None:
            _LOG.info(
                "[%s/%s] found BLE device: name=%r address=%s matched_by=%s",
                self._target_name,
                self._adapter,
                getattr(device, "name", None),
                getattr(device, "address", None),
                "address" if address_match is not None else "name",
            )
            return device

        raise RuntimeError(
            f"BLE device not found after {self._scan_timeout_s}s on adapter={self._adapter}: "
            f"name={self._target_name!r} address={self._target_address!r}"
        )
