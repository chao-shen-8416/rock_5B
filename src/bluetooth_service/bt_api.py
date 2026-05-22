from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from .bt_stack import BleStack


_LOG = logging.getLogger(__name__)


MessageCallback = Callable[[str], Awaitable[None]]


@dataclass
class TextCodec:
    codec: str = "utf-8"
    newline: str = "\n"


class BluetoothApi:
    """High-level UTF-8 text API on top of BLE GATT characteristics."""

    def __init__(self, stack: BleStack, codec: TextCodec) -> None:
        self._stack = stack
        self._codec = codec
        self._on_message: Optional[MessageCallback] = None

        self._rx_buf = bytearray()
        self._stack.set_notify_callback(self._handle_notify)

    def on_message(self, cb: MessageCallback) -> None:
        self._on_message = cb

    async def send_text(self, text: str, add_newline: bool = True) -> None:
        await self._stack.ensure_connected()

        payload = text
        if add_newline and self._codec.newline:
            payload += self._codec.newline

        data = payload.encode(self._codec.codec, errors="strict")
        await self._stack.send(data)

    async def _handle_notify(self, data: bytes) -> None:
        # Accumulate and split by newline for message framing.
        self._rx_buf.extend(data)
        if not self._codec.newline:
            await self._emit(self._rx_buf)
            self._rx_buf.clear()
            return

        nl = self._codec.newline.encode(self._codec.codec, errors="ignore")
        while True:
            idx = self._rx_buf.find(nl)
            if idx < 0:
                break
            frame = bytes(self._rx_buf[:idx])
            del self._rx_buf[: idx + len(nl)]
            await self._emit(frame)

    async def _emit(self, frame: bytes) -> None:
        # 自动编码检测与适配
        codecs_to_try = [self._codec.codec, 'utf-8', 'gbk', 'latin1']
        text = None
        for codec in codecs_to_try:
            try:
                text = frame.decode(codec)
                _LOG.info(f"RX decode success with codec: {codec}")
                break
            except Exception:
                continue
        if text is None:
            # 全部解码失败，输出十六进制
            hex_str = frame.hex()
            _LOG.warning(f"RX decode failed, raw hex: {hex_str}")
            text = f"[HEX]{hex_str}"

        # 输出原始bytes和解码内容，便于调试
        _LOG.info(f"RX raw bytes: {frame.hex()}")
        _LOG.info(f"RX text: {text}")

        if self._on_message:
            try:
                await self._on_message(text)
            except Exception:
                _LOG.exception("on_message callback failed")
        else:
            _LOG.info("RX: %s", text)


async def print_messages(text: str) -> None:
    _LOG.info("RX: %s", text)
    await asyncio.sleep(0)
