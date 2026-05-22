from __future__ import annotations

import argparse
import json
import logging
import socket
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Iterable, List, Optional, Tuple

import numpy as np

from continuous_infer_runtime_rknn import (
    RknnClassifier,
    _restore_missing_subject_prefix,
    _score_segments_simple,
    _segments_to_words,
    _strip_banned_from_text,
    cluster_windows,
    infer_windows_on_sequence,
    load_label2class,
    load_normalize,
)


LOG = logging.getLogger("rtt_linux_infer")

MAGIC = b"SBL1"
VERSION = 1
TYPE_PAIRED_SAMPLE_BATCH = 1
TYPE_INFERENCE_RESULT = 2
TYPE_SESSION_START = 3
TYPE_SESSION_APPEND = 4
TYPE_SESSION_END = 5
TYPE_ACK = 6
TYPE_ERROR = 255

HEADER = struct.Struct("<4sHHIHHI")
SAMPLE_PREFIX = struct.Struct("<IIIB3x")
IMU_COUNT = 69
SAMPLE_INT32 = struct.Struct("<" + ("i" * (IMU_COUNT * 2)))
SAMPLE_SIZE = SAMPLE_PREFIX.size + SAMPLE_INT32.size


@dataclass
class PairedSample:
    frame_seq: int
    left_ts_ms: int
    right_ts_ms: int
    interpolated: bool
    left_imu: List[int]
    right_imu: List[int]


@dataclass
class BinaryMessage:
    msg_type: int
    seq: int
    sample_count: int
    flags: int
    payload: bytes


def _parse_int_csv(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).replace("，", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def _parse_str_csv(s: str) -> List[str]:
    out: List[str] = []
    seen = set()
    for part in str(s).replace("，", ",").split(","):
        item = part.strip()
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        chunk = stream.read(n - len(chunks))
        if not chunk:
            raise EOFError("stream closed")
        chunks.extend(chunk)
    return bytes(chunks)


def _validate_imu(values: Iterable[int], *, name: str) -> List[int]:
    out = [int(x) for x in values]
    if len(out) != IMU_COUNT:
        raise ValueError(f"{name} must contain {IMU_COUNT} values, got {len(out)}")
    return out


class LinuxInferenceEngine:
    def __init__(
        self,
        *,
        rknn_path: str,
        dataset_dir: str,
        active_hand: str,
        win_len_ensemble: str,
        win_len_candidates: Tuple[int, ...],
        win_len: int,
        step: int,
        conf_low: float,
        energy_threshold: float,
        min_consecutive_windows: int,
        gap_merge_max: int,
        remove_words: List[str],
        core_mask: Optional[int] = None,
    ) -> None:
        self._rknn_path = rknn_path
        self._dataset_dir = dataset_dir
        self._active_hand = active_hand
        self._win_len_ensemble = win_len_ensemble
        self._win_len_candidates = win_len_candidates
        self._win_len = int(win_len)
        self._step = int(step)
        self._conf_low = float(conf_low)
        self._energy_threshold = float(energy_threshold)
        self._min_consecutive_windows = int(min_consecutive_windows)
        self._gap_merge_max = int(gap_merge_max)
        self._remove_words = list(remove_words)
        self._core_mask = core_mask

        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._label2class = {}
        self._clf: Optional[RknnClassifier] = None

    def open(self) -> None:
        LOG.info("loading normalize/meta: %s", self._dataset_dir)
        self._mean, self._std = load_normalize(self._dataset_dir)
        self._label2class = load_label2class(self._dataset_dir)

        LOG.info("loading RKNN model: %s", self._rknn_path)
        self._clf = RknnClassifier(rknn_path=self._rknn_path, core_mask=self._core_mask)
        self._clf.open()
        LOG.info("RKNN runtime ready")

    def close(self) -> None:
        if self._clf is not None:
            self._clf.close()
            self._clf = None

    def infer(self, samples: List[PairedSample]) -> dict:
        if self._clf is None or self._mean is None or self._std is None:
            raise RuntimeError("inference engine is not open")

        if not samples:
            return {
                "sentence": "",
                "recognized_words": [],
                "segments": [],
                "candidates": [],
                "sample_count": 0,
            }

        seq = np.asarray(
            [s.left_imu + s.right_imu for s in samples],
            dtype=np.float32,
        )

        if self._win_len_ensemble == "auto":
            win_lens = [int(x) for x in self._win_len_candidates if int(x) > 0]
            if not win_lens:
                win_lens = [self._win_len]
        else:
            win_lens = [self._win_len]

        banned = set(self._remove_words)
        candidates: List[dict] = []
        for wl in win_lens:
            preds = infer_windows_on_sequence(
                seq,
                clf=self._clf,
                mean=self._mean,
                std=self._std,
                active_hand=self._active_hand,
                win_len=wl,
                step=self._step,
                conf_low=self._conf_low,
                energy_threshold=self._energy_threshold,
            )
            segments = cluster_windows(
                preds,
                min_consecutive_windows=self._min_consecutive_windows,
                gap_merge_max=self._gap_merge_max,
            )
            if banned:
                filtered = [
                    seg
                    for seg in segments
                    if self._label2class.get(int(seg["word"]), str(seg["word"])) not in banned
                ]
            else:
                filtered = segments

            words = _segments_to_words(filtered, self._label2class)
            candidates.append(
                {
                    "win_len": int(wl),
                    "segments": segments,
                    "segments_filtered": filtered,
                    "words": words,
                    "score": _score_segments_simple(filtered),
                }
            )

        best = max(candidates, key=lambda item: item["score"]) if candidates else None
        best_segments = best["segments_filtered"] if best else []
        recognized_words = _segments_to_words(best_segments, self._label2class)
        sentence = "".join(recognized_words)
        if self._remove_words:
            sentence = _strip_banned_from_text(sentence, self._remove_words)
        sentence = _restore_missing_subject_prefix(sentence, recognized_words)

        return {
            "sentence": sentence,
            "recognized_words": recognized_words,
            "segments": best_segments,
            "candidates": [
                {"win_len": c["win_len"], "words": c["words"], "score": c["score"]}
                for c in candidates
            ],
            "sample_count": len(samples),
            "frame_seq_first": int(samples[0].frame_seq),
            "frame_seq_last": int(samples[-1].frame_seq),
        }


class SessionBuffer:
    def __init__(self, max_samples: int) -> None:
        self._max_samples = int(max_samples)
        self._samples: List[PairedSample] = []
        self._active = False
        self._session_id = 0
        self._started_at = 0.0

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def active(self) -> bool:
        return self._active

    def start(self, seq: int) -> dict:
        self._samples.clear()
        self._active = True
        self._session_id = int(seq)
        self._started_at = time.monotonic()
        return {
            "status": "started",
            "seq": int(seq),
            "session_id": self._session_id,
            "sample_count": 0,
        }

    def append(self, samples: List[PairedSample]) -> dict:
        if not self._active:
            raise RuntimeError("session is not active; send start first")
        if self.sample_count + len(samples) > self._max_samples:
            raise RuntimeError(
                f"too many samples: current={self.sample_count} append={len(samples)} "
                f"max={self._max_samples}"
            )
        self._samples.extend(samples)
        return {
            "status": "appended",
            "session_id": self._session_id,
            "appended": len(samples),
            "sample_count": self.sample_count,
        }

    def finish(self) -> List[PairedSample]:
        if not self._active:
            raise RuntimeError("session is not active; send start first")
        self._active = False
        return list(self._samples)

    def clear(self) -> None:
        self._samples.clear()
        self._active = False


def decode_binary_message(header: bytes, payload: bytes, crc_bytes: bytes) -> BinaryMessage:
    magic, version, msg_type, seq, sample_count, _flags, payload_len = HEADER.unpack(header)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"unsupported protocol version: {version}")
    if payload_len != len(payload):
        raise ValueError(f"payload length mismatch: header={payload_len} actual={len(payload)}")

    expected_crc = struct.unpack("<I", crc_bytes)[0]
    actual_crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"crc mismatch: expected=0x{expected_crc:08x} actual=0x{actual_crc:08x}")

    return BinaryMessage(
        msg_type=int(msg_type),
        seq=int(seq),
        sample_count=int(sample_count),
        flags=int(_flags),
        payload=payload,
    )


def decode_binary_samples(payload: bytes, sample_count: int) -> List[PairedSample]:
    if len(payload) != int(sample_count) * SAMPLE_SIZE:
        raise ValueError(
            f"payload size mismatch: sample_count={sample_count} "
            f"expected={int(sample_count) * SAMPLE_SIZE} actual={len(payload)}"
        )

    samples: List[PairedSample] = []
    offset = 0
    for _ in range(int(sample_count)):
        frame_seq, left_ts_ms, right_ts_ms, interpolated = SAMPLE_PREFIX.unpack_from(payload, offset)
        offset += SAMPLE_PREFIX.size
        values = list(SAMPLE_INT32.unpack_from(payload, offset))
        offset += SAMPLE_INT32.size
        samples.append(
            PairedSample(
                frame_seq=int(frame_seq),
                left_ts_ms=int(left_ts_ms),
                right_ts_ms=int(right_ts_ms),
                interpolated=bool(interpolated),
                left_imu=values[:IMU_COUNT],
                right_imu=values[IMU_COUNT:],
            )
        )
    return samples


def decode_binary_request(header: bytes, payload: bytes, crc_bytes: bytes) -> Tuple[int, List[PairedSample]]:
    msg = decode_binary_message(header, payload, crc_bytes)
    if msg.msg_type != TYPE_PAIRED_SAMPLE_BATCH:
        raise ValueError(f"unsupported message type: {msg.msg_type}")
    return msg.seq, decode_binary_samples(msg.payload, msg.sample_count)


def encode_binary_response(seq: int, msg_type: int, status: int, obj: dict) -> bytes:
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header = HEADER.pack(MAGIC, VERSION, int(msg_type), int(seq), 0, int(status), len(payload))
    crc = struct.pack("<I", zlib.crc32(header + payload) & 0xFFFFFFFF)
    return header + payload + crc


def serve_binary_stream(
    stream_in: BinaryIO,
    stream_out: BinaryIO,
    engine: LinuxInferenceEngine,
    session: SessionBuffer,
) -> None:
    while True:
        header = _read_exact(stream_in, HEADER.size)
        magic = header[:4]
        if magic != MAGIC:
            raise ValueError(f"bad magic: {magic!r}")
        payload_len = HEADER.unpack(header)[6]
        payload = _read_exact(stream_in, payload_len)
        crc_bytes = _read_exact(stream_in, 4)

        seq = 0
        start = time.monotonic()
        try:
            msg = decode_binary_message(header, payload, crc_bytes)
            seq = msg.seq

            if msg.msg_type == TYPE_PAIRED_SAMPLE_BATCH:
                samples = decode_binary_samples(msg.payload, msg.sample_count)
                result = engine.infer(samples)
                result["seq"] = seq
                result["latency_ms"] = round((time.monotonic() - start) * 1000.0, 3)
                response = encode_binary_response(seq, TYPE_INFERENCE_RESULT, 0, result)
                LOG.info(
                    "single batch seq=%s samples=%d sentence=%r latency_ms=%.3f",
                    seq,
                    len(samples),
                    result.get("sentence", ""),
                    result["latency_ms"],
                )
            elif msg.msg_type == TYPE_SESSION_START:
                out = session.start(seq)
                response = encode_binary_response(seq, TYPE_ACK, 0, out)
                LOG.info("session start seq=%s", seq)
            elif msg.msg_type == TYPE_SESSION_APPEND:
                samples = decode_binary_samples(msg.payload, msg.sample_count)
                out = session.append(samples)
                out["seq"] = seq
                response = encode_binary_response(seq, TYPE_ACK, 0, out)
                LOG.debug("session append seq=%s appended=%d total=%d", seq, len(samples), session.sample_count)
            elif msg.msg_type == TYPE_SESSION_END:
                samples = session.finish()
                result = engine.infer(samples)
                result["seq"] = seq
                result["session_id"] = session.session_id
                result["latency_ms"] = round((time.monotonic() - start) * 1000.0, 3)
                response = encode_binary_response(seq, TYPE_INFERENCE_RESULT, 0, result)
                LOG.info(
                    "session end seq=%s samples=%d sentence=%r latency_ms=%.3f",
                    seq,
                    len(samples),
                    result.get("sentence", ""),
                    result["latency_ms"],
                )
            else:
                raise ValueError(f"unsupported message type: {msg.msg_type}")
        except Exception as exc:
            LOG.exception("binary request failed")
            response = encode_binary_response(seq, TYPE_ERROR, 1, {"seq": seq, "error": str(exc)})

        stream_out.write(response)
        stream_out.flush()


def _samples_from_json_obj(obj: dict) -> Tuple[int, List[PairedSample]]:
    seq = int(obj.get("seq", 0))
    raw_samples = obj.get("samples")
    if raw_samples is None:
        raw_samples = [obj]
    if not isinstance(raw_samples, list):
        raise ValueError("'samples' must be a list")

    samples: List[PairedSample] = []
    for idx, item in enumerate(raw_samples):
        if not isinstance(item, dict):
            raise ValueError(f"samples[{idx}] must be an object")
        left = _validate_imu(item.get("left_imu", []), name=f"samples[{idx}].left_imu")
        right = _validate_imu(item.get("right_imu", []), name=f"samples[{idx}].right_imu")
        samples.append(
            PairedSample(
                frame_seq=int(item.get("frame_seq", idx)),
                left_ts_ms=int(item.get("left_ts_ms", item.get("timestamp_ms", 0))),
                right_ts_ms=int(item.get("right_ts_ms", item.get("timestamp_ms", 0))),
                interpolated=bool(item.get("interpolated", False)),
                left_imu=left,
                right_imu=right,
            )
        )
    return seq, samples


def serve_json_lines(stream_in, stream_out, engine: LinuxInferenceEngine, session: SessionBuffer) -> None:
    for line in stream_in:
        line = line.strip()
        if not line:
            continue
        start = time.monotonic()
        seq = 0
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("request must be a JSON object")
            seq = int(obj.get("seq", 0))
            cmd = str(obj.get("cmd", "infer")).strip().lower()

            if cmd in ("start", "session_start"):
                result = session.start(seq)
                response = {"ok": True, "data": result}
                LOG.info("session start seq=%s", seq)
            elif cmd in ("append", "sample", "samples", "session_append"):
                _seq, samples = _samples_from_json_obj(obj)
                result = session.append(samples)
                result["seq"] = seq
                response = {"ok": True, "data": result}
                LOG.debug("session append seq=%s appended=%d total=%d", seq, len(samples), session.sample_count)
            elif cmd in ("end", "stop", "finish", "session_end"):
                samples = session.finish()
                result = engine.infer(samples)
                result["seq"] = seq
                result["session_id"] = session.session_id
                result["latency_ms"] = round((time.monotonic() - start) * 1000.0, 3)
                response = {"ok": True, "data": result}
                LOG.info(
                    "session end seq=%s samples=%d sentence=%r latency_ms=%.3f",
                    seq,
                    len(samples),
                    result.get("sentence", ""),
                    result["latency_ms"],
                )
            elif cmd in ("clear", "reset"):
                session.clear()
                response = {"ok": True, "data": {"seq": seq, "status": "cleared"}}
            elif cmd in ("infer", "infer_batch"):
                _seq, samples = _samples_from_json_obj(obj)
                result = engine.infer(samples)
                result["seq"] = seq
                result["latency_ms"] = round((time.monotonic() - start) * 1000.0, 3)
                response = {"ok": True, "data": result}
                LOG.info(
                    "single batch seq=%s samples=%d sentence=%r latency_ms=%.3f",
                    seq,
                    len(samples),
                    result.get("sentence", ""),
                    result["latency_ms"],
                )
            else:
                raise ValueError(f"unknown cmd: {cmd}")
        except Exception as exc:
            LOG.exception("json request failed")
            response = {"ok": False, "seq": seq, "error": str(exc)}
        stream_out.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream_out.flush()


def serve_tcp(args: argparse.Namespace, engine: LinuxInferenceEngine, session: SessionBuffer) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.host, int(args.port)))
        srv.listen(1)
        LOG.info("listening on tcp://%s:%s mode=%s", args.host, args.port, args.protocol)
        while True:
            conn, addr = srv.accept()
            LOG.info("client connected: %s", addr)
            with conn:
                r = conn.makefile("rb")
                w = conn.makefile("wb")
                try:
                    if args.protocol == "binary":
                        serve_binary_stream(r, w, engine, session)
                    else:
                        text_in = conn.makefile("r", encoding="utf-8", newline="\n")
                        text_out = conn.makefile("w", encoding="utf-8", newline="\n")
                        serve_json_lines(text_in, text_out, engine, session)
                except EOFError:
                    LOG.info("client disconnected: %s", addr)
                except Exception:
                    LOG.exception("client session failed: %s", addr)


def serve_serial(args: argparse.Namespace, engine: LinuxInferenceEngine, session: SessionBuffer) -> None:
    try:
        import serial  # type: ignore
    except Exception as exc:
        raise RuntimeError("missing dependency: pip3 install pyserial") from exc

    LOG.info("opening serial %s @ %s mode=%s", args.device, args.baud, args.protocol)
    with serial.Serial(args.device, int(args.baud), timeout=None) as ser:
        if args.protocol == "binary":
            serve_binary_stream(ser, ser, engine, session)
        else:
            text_in = ser
            text_out = ser
            serve_json_lines(
                (line.decode("utf-8", errors="strict") for line in iter(text_in.readline, b"")),
                _SerialTextWriter(text_out),
                engine,
                session,
            )


class _SerialTextWriter:
    def __init__(self, ser) -> None:
        self._ser = ser

    def write(self, text: str) -> None:
        self._ser.write(text.encode("utf-8"))

    def flush(self) -> None:
        self._ser.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Linux-side RKNN inference service for ROCK5B RTT/Linux deployment"
    )
    p.add_argument("--transport", choices=["tcp", "serial", "stdio"], default="tcp")
    p.add_argument("--protocol", choices=["binary", "json"], default="binary")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--device", default="/dev/ttyFIQ0")
    p.add_argument("--baud", type=int, default=921600)

    p.add_argument("--rknn", default="models/signblstm_rk3588.rknn")
    p.add_argument("--dataset_dir", default="data/processed/final_blstm_dataset")
    p.add_argument("--active_hand", choices=["left", "right", "both"], default="both")
    p.add_argument("--win_len_ensemble", choices=["auto", "off"], default="auto")
    p.add_argument("--win_len_candidates", default="16,20")
    p.add_argument("--win_len", type=int, default=20)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--conf_low", type=float, default=0.30)
    p.add_argument("--energy_threshold", type=float, default=0.0)
    p.add_argument("--min_consecutive_windows", type=int, default=2)
    p.add_argument("--gap_merge_max", type=int, default=5)
    p.add_argument("--remove_words", default="")
    p.add_argument("--core_mask", type=int, default=None)
    p.add_argument("--max_session_samples", type=int, default=20000)
    p.add_argument("--log_level", default="INFO")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    engine = LinuxInferenceEngine(
        rknn_path=args.rknn,
        dataset_dir=args.dataset_dir,
        active_hand=args.active_hand,
        win_len_ensemble=args.win_len_ensemble,
        win_len_candidates=tuple(_parse_int_csv(args.win_len_candidates)),
        win_len=args.win_len,
        step=args.step,
        conf_low=args.conf_low,
        energy_threshold=args.energy_threshold,
        min_consecutive_windows=args.min_consecutive_windows,
        gap_merge_max=args.gap_merge_max,
        remove_words=_parse_str_csv(args.remove_words),
        core_mask=args.core_mask,
    )
    engine.open()
    session = SessionBuffer(max_samples=args.max_session_samples)
    try:
        if args.transport == "tcp":
            serve_tcp(args, engine, session)
        elif args.transport == "serial":
            serve_serial(args, engine, session)
        else:
            if args.protocol == "binary":
                serve_binary_stream(sys.stdin.buffer, sys.stdout.buffer, engine, session)
            else:
                serve_json_lines(sys.stdin, sys.stdout, engine, session)
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
