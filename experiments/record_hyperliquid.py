"""Record Hyperliquid order book + trades for spot pairs from now on (no history is available for free).

Subscribes to l2Book (full ~20-level snapshot on every change) and trades over the public WebSocket and
appends every message, tagged with local receive time `recv_ms`, to hourly gzipped JSONL files:
    <root>/<channel>/<coin>/YYYYMMDD/HH.jsonl.gz
Reconnects forever; pings every 30s (the server drops connections idle for 60s).
Default coins: @703 = SPYX/USDC, @704 = QQQX/USDC."""
import argparse
import gzip
import json
import os
import threading
import time
from datetime import datetime, timezone

import sys

try:
    from websocket import WebSocketApp
except ImportError:     # missing, or the unrelated `websocket` package shadowing websocket-client
    sys.exit(f'{sys.executable} lacks websocket-client: run `"{sys.executable}" -m pip uninstall -y websocket` '
             f'then `"{sys.executable}" -m pip install websocket-client`')

URL = 'wss://api.hyperliquid.xyz/ws'


class Writer:
    def __init__(self, root):
        self.root, self.files, self.n = root, {}, 0

    def write(self, channel, coin, recv_ms, data):
        hour = datetime.fromtimestamp(recv_ms / 1e3, timezone.utc).strftime('%Y%m%d/%H')
        key = (channel, coin)
        f = self.files.get(key)
        if f is None or f[0] != hour:
            if f is not None:
                f[1].close()
            path = os.path.join(self.root, channel, coin.replace('@', 'at'), hour + '.jsonl.gz')
            os.makedirs(os.path.dirname(path), exist_ok=True)
            f = self.files[key] = (hour, gzip.open(path, 'at', encoding='utf-8'))
        f[1].write(json.dumps({'recv_ms': recv_ms, 'data': data}, separators=(',', ':')) + '\n')
        self.n += 1
        if self.n % 200 == 0:
            f[1].flush()

    def flush(self):
        for _, fh in self.files.values():
            fh.flush()


def run(coins, root):
    w = Writer(root)
    counts = {}

    def on_open(ws):
        for c in coins:
            for t in ('l2Book', 'trades'):
                ws.send(json.dumps({'method': 'subscribe', 'subscription': {'type': t, 'coin': c}}))
        print(time.strftime('%H:%M:%S'), 'connected, subscribed', coins, flush=True)

        def pinger():
            while ws.sock and ws.sock.connected:
                time.sleep(30)
                try:
                    ws.send('{"method":"ping"}')
                    w.flush()
                except Exception:
                    return
        threading.Thread(target=pinger, daemon=True).start()

    def on_message(ws, msg):
        recv_ms = int(time.time() * 1000)
        m = json.loads(msg)
        ch = m.get('channel')
        if ch == 'l2Book':
            w.write('l2Book', m['data']['coin'], recv_ms, m['data'])
        elif ch == 'trades' and m['data']:
            w.write('trades', m['data'][0]['coin'], recv_ms, m['data'])
        else:
            return
        counts[ch] = counts.get(ch, 0) + 1
        if sum(counts.values()) % 5000 == 0:
            print(time.strftime('%H:%M:%S'), counts, flush=True)

    def on_error(ws, err):
        print(time.strftime('%H:%M:%S'), 'error', err, flush=True)

    while True:
        ws = WebSocketApp(URL, on_open=on_open, on_message=on_message, on_error=on_error)
        ws.run_forever()
        w.flush()
        print(time.strftime('%H:%M:%S'), 'disconnected; reconnecting in 5s', flush=True)
        time.sleep(5)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--coins', nargs='+', default=['@703', '@704'])
    p.add_argument('--root', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'hyperliquid'))
    a = p.parse_args()
    run(a.coins, os.path.abspath(a.root))
