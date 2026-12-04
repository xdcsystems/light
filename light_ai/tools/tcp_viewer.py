#!/usr/bin/env python3
# Usage: python3 -I tools/tcp_viewer.py --port 1234 [--host 127.0.0.1] [--secs 60] [--reconnect]
#            [--segment OUT.ts [--segment-after 5]] [--dump OUT.ts]
#            [--rate-Bps 46080 --throttle-secs 30] [--recv-size 65536] [--rcvbuf BYTES]
#
# TCP pull viewer of the light_ai stream (--net): connects (retry every 0.2 s until the deadline), reads until EOF or
# the deadline and prints one summary line `viewer: bytes=N span_s=X.X conns=K`. One tool for the loopback viewers
# of earlier experiments (artifacts/scripts/{pr182/sink,pr183/consumer,s1_forensics/viewer,pr_rtsp_tcp/viewer,
# pr_encode_pacer/viewer,throttled_client,pr175/tsdump}.py); those stay as they are, new runs use this one.
#   --secs 0          no deadline: run until EOF (or, with --reconnect, until SIGTERM / SIGINT)
#   --reconnect       after EOF or a socket error, reconnect after 0.5 s (prints `viewer: bytes so far N` each time)
#   --segment OUT.ts  after --segment-after s of stream, save complete video PES (stream_id 0xE0-0xEF) to OUT.ts and
#                     print `segment: pes=N wall_start=T wall_end=T dwall_s=D` (monotonic arrival times of the first
#                     and last saved PES start)
#   --dump OUT.ts     save every received byte; OUT.ts.chunks.csv gets `t_ns,offset,len` per recv (monotonic_ns)
#   --rate-Bps R      for the first --throttle-secs s, sleep len/R after each recv (a slow client); SO_RCVBUF from
#                     --rcvbuf is set BEFORE connect (the old throttled_client.py set it after: figures may differ)
# SIGTERM / SIGINT stop the run cleanly and still print the summary.
# Exit: 0 at least one connection, 1 never connected, 2 bad arguments.
# Output files are run output: put them under build/ (created here if missing); never into dataset*/ or artifacts/.
import argparse
import os
import signal
import socket
import sys
import time

TS_PACKET = 188


def parse_args():
    p = argparse.ArgumentParser(description='TCP pull viewer of the light_ai stream')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--secs', type=float, default=60.0, help='deadline in seconds; 0 = none')
    p.add_argument('--reconnect', action='store_true')
    p.add_argument('--segment', help='save complete video PES to this TS file')
    p.add_argument('--segment-after', type=float, default=5.0)
    p.add_argument('--dump', help='save every byte here, with <dump>.chunks.csv')
    p.add_argument('--rate-Bps', type=float, default=0.0, help='throttled read rate in bytes/s; 0 = full speed')
    p.add_argument('--throttle-secs', type=float, default=0.0, help='throttle only this long from the start; 0 = all run')
    p.add_argument('--recv-size', type=int, default=65536)
    p.add_argument('--rcvbuf', type=int, default=0, help='SO_RCVBUF before connect; 0 = system default')
    a = p.parse_args()
    if a.port <= 0 or a.port > 65535 or a.secs < 0 or a.recv_size <= 0 or a.rate_Bps < 0 or a.rcvbuf < 0:
        p.error('bad --port / --secs / --recv-size / --rate-Bps / --rcvbuf')
    return a


def open_out(path, mode):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    return open(path, mode)


def video_pes_start(p):
    if not p[1] & 0x40 or not p[3] & 0x10:  # PUSI and a payload
        return False
    off = 4 + (1 + p[4] if p[3] & 0x20 else 0)  # skip the adaptation field
    return off + 4 <= TS_PACKET and p[off:off + 3] == b'\x00\x00\x01' and 0xE0 <= p[off + 3] <= 0xEF


class Segment:
    """Complete video PES after `after` s of stream; a PES is written when the next one starts."""

    def __init__(self, path, after):
        self.out, self.after = open_out(path, 'wb'), after
        self.buf, self.pending = bytearray(), bytearray()
        self.t_pending, self.t0, self.t1, self.pes = None, None, None, 0

    def feed(self, chunk, now, first):
        self.buf += chunk
        pos = 0
        while pos + TS_PACKET <= len(self.buf):
            if self.buf[pos] != 0x47:
                pos += 1
                continue
            pkt = bytes(self.buf[pos:pos + TS_PACKET])
            pos += TS_PACKET
            self.packet(pkt, now, first)
        del self.buf[:pos]

    def packet(self, pkt, now, first):
        if not video_pes_start(pkt):
            if self.t_pending is not None:
                self.pending += pkt
            return
        if self.t_pending is not None:  # the previous PES is complete: save it
            self.out.write(self.pending)
            self.t0 = self.t_pending if self.t0 is None else self.t0
            self.t1 = self.t_pending
            self.pes += 1
        self.pending = bytearray(pkt)
        self.t_pending = now if now - first >= self.after else None

    def close(self):
        self.out.close()
        if self.t0 is not None:
            print(f'segment: pes={self.pes} wall_start={self.t0:.6f} wall_end={self.t1:.6f} dwall_s={self.t1 - self.t0:.6f}')


class Dump:
    def __init__(self, path):
        self.out, self.csv, self.off = open_out(path, 'wb'), open_out(path + '.chunks.csv', 'w'), 0

    def feed(self, chunk):
        self.out.write(chunk)
        self.csv.write('%d,%d,%d\n' % (time.monotonic_ns(), self.off, len(chunk)))
        self.off += len(chunk)

    def close(self):
        self.out.close()
        self.csv.close()


class Viewer:
    def __init__(self, a):
        self.a = a
        self.start = time.monotonic()
        self.deadline = self.start + a.secs if a.secs > 0 else None
        self.stop = False
        self.total, self.conns, self.first, self.last = 0, 0, None, None
        self.segment = Segment(a.segment, a.segment_after) if a.segment else None
        self.dump = Dump(a.dump) if a.dump else None

    def running(self):
        return not self.stop and (self.deadline is None or time.monotonic() < self.deadline)

    def connect(self):
        while self.running():
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if self.a.rcvbuf:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.a.rcvbuf)
            s.settimeout(1.0)
            try:
                s.connect((self.a.host, self.a.port))
                self.conns += 1
                return s
            except OSError:
                s.close()
                time.sleep(0.2)
        return None

    def throttle(self, n):
        if self.a.rate_Bps <= 0:
            return
        if self.a.throttle_secs <= 0 or time.monotonic() - self.start < self.a.throttle_secs:
            time.sleep(n / self.a.rate_Bps)

    def take(self, chunk):
        self.last = time.monotonic()
        self.first = self.first or self.last
        self.total += len(chunk)
        if self.segment:
            self.segment.feed(chunk, self.last, self.first)
        if self.dump:
            self.dump.feed(chunk)
        self.throttle(len(chunk))

    def read(self, s):
        """Reads one connection until EOF, a socket error, the deadline or a stop signal."""
        with s:
            while self.running():
                try:
                    chunk = s.recv(self.a.recv_size)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                self.take(chunk)

    def run(self):
        s = self.connect()
        while s is not None:
            self.read(s)
            if not self.a.reconnect or not self.running():
                break
            print('viewer: bytes so far', self.total, flush=True)
            time.sleep(0.5)
            s = self.connect()
        span = (self.last - self.first) if self.first else 0.0
        print(f'viewer: bytes={self.total} span_s={span:.1f} conns={self.conns}', flush=True)
        if self.segment:
            self.segment.close()
        if self.dump:
            self.dump.close()
        return 0 if self.conns else 1


def main():
    v = Viewer(parse_args())

    def on_signal(*_):
        v.stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    return v.run()


if __name__ == '__main__':
    sys.exit(main())
