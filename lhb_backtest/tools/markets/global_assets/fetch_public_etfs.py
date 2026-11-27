"""Bounded free Yahoo daily ETF acquisition; raw replies and one shared panel."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

SYMBOLS = ('SPY', 'EFA', 'IEF', 'VNQ', 'DBC', 'BIL')
ROOT = Path(__file__).resolve().parents[3]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(symbol, raw, calendar):
    payload = json.loads(raw)
    if payload['chart'].get('error') or len(payload['chart'].get('result') or []) != 1:
        raise ValueError('Source response is not one successful history')
    x = payload['chart']['result'][0]
    if x['meta'].get('symbol') != symbol:
        raise ValueError('Response symbol differs from requested ETF')
    if x['meta']['currency'] != 'USD' or x['meta']['exchangeTimezoneName'] != 'America/New_York':
        raise ValueError('Unexpected currency/timezone')
    stamps = pd.to_datetime(x['timestamp'], unit='s', utc=True)
    quote = x['indicators']['quote'][0]
    out = pd.DataFrame({k: quote[k] for k in ('open', 'high', 'low', 'close', 'volume')})
    out['adjusted_close'] = x['indicators']['adjclose'][0]['adjclose']
    if len(out) != len(stamps):
        raise ValueError('Source arrays have different lengths')
    out['date'] = stamps.tz_convert('America/New_York').strftime('%Y-%m-%d')
    out['symbol'] = symbol
    out['source_bar_timestamp'] = stamps
    if out['date'].duplicated().any() or not out['date'].is_monotonic_increasing:
        raise ValueError('Duplicate or unordered daily observations')
    if set(out['date']) - set(calendar['date']):
        raise ValueError('Daily observation outside frozen trading calendar')
    p = out[['open', 'high', 'low', 'close', 'adjusted_close']].to_numpy(float)
    if not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError('Missing/nonpositive source prices; do not fill')
    if ((out['high'] + 1e-6 < out[['open', 'close']].max(axis=1)) |
            (out['low'] - 1e-6 > out[['open', 'close']].min(axis=1)) |
            (out['high'] < out['low'])).any():
        raise ValueError('Inconsistent source OHLC')
    factor = out['adjusted_close'] / out['close']
    out['adjusted_open'] = out['open'] * factor
    out['adjusted_high'] = out['high'] * factor
    out['adjusted_low'] = out['low'] * factor
    out = out.merge(calendar, on='date', how='left', validate='one_to_one')
    out['signal_available_at'] = out['session_close'] + pd.Timedelta(minutes=5)
    expected = calendar.loc[calendar['date'].between(out['date'].min(), '2025-12-31'), 'date']
    missing = sorted(set(expected) - set(out['date']))
    if missing:
        raise ValueError(f'{symbol} missing declared sessions: {missing[:15]}')
    events = x.get('events', {})
    return out, dict(symbol=symbol, rows=len(out), start=out['date'].min(), end=out['date'].max(),
                     dividend_events=len(events.get('dividends', {})), split_events=len(events.get('splits', {})),
                     missing_sessions=missing, current_metadata_used_for_signals=False)


def acquire(folder):
    import exchange_calendars as xc
    folder = folder.resolve()
    if not folder.is_relative_to(ROOT):
        raise ValueError('Use a project-owned source directory')
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'receipt.json'
    if receipt.exists():
        r = json.loads(receipt.read_text('utf-8'))
        for name, expected in r['file_sha256'].items():
            if sha(folder/name) != expected:
                raise ValueError('Saved source content changed')
        print(json.dumps({'status': 'reused', 'rows': r['rows']})); return
    cal = xc.get_calendar('XNYS', start='2006-01-01', end='2025-12-31').schedule
    calendar = pd.DataFrame({'date': cal.index.strftime('%Y-%m-%d'),
                             'session_open': cal['open'].to_numpy(), 'session_close': cal['close'].to_numpy()})
    for k in ('session_open', 'session_close'):
        calendar[k] = pd.to_datetime(calendar[k], utc=True)
    calendar.to_parquet(folder/'calendar.parquet', index=False)
    ledger = folder/'requests.jsonl'
    previous = [json.loads(s) for s in ledger.read_text('utf-8').splitlines()] if ledger.exists() else []
    count = len(previous)
    downloaded = sum(json.loads(p.read_text('utf-8')).get('bytes',0) for p in folder.glob('*.request_*.json'))
    session = requests.Session()
    session.headers['User-Agent'] = 'Mozilla/5.0'
    panels, checks = [], []
    for symbol in SYMBOLS:
        raw = folder/(symbol+'.json')
        if not raw.exists():
            for attempt in range(2):
                if count >= 12 or downloaded >= 20*1024**2:
                    raise ValueError('Acquisition request/byte budget exhausted')
                url = 'https://query1.finance.yahoo.com/v8/finance/chart/'+symbol
                params = dict(period1=1136073600, period2=1767225600, interval='1d', events='div,splits', includeAdjustedClose='true')
                count += 1
                record = dict(request=count, symbol=symbol, url=url, params=params, at=datetime.now(timezone.utc).isoformat())
                with ledger.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(record)+'\n'); f.flush()
                response = session.get(url, params=params, timeout=45)
                downloaded += len(response.content)
                save(folder/(symbol+f'.request_{count}.json'), {**record, 'status':response.status_code, 'bytes':len(response.content)})
                if downloaded > 20*1024**2:
                    raise ValueError('Acquisition byte budget exhausted')
                if response.status_code == 200:
                    raw.write_bytes(response.content); break
                if response.status_code not in (429, 500, 502, 503, 504) or attempt == 1:
                    response.raise_for_status()
                time.sleep(5)
        panel, check = parse(symbol, raw.read_bytes(), calendar)
        panels.append(panel); checks.append(check)
        print(json.dumps(check), flush=True)
    panel = pd.concat(panels, ignore_index=True).sort_values(['date', 'symbol']).reset_index(drop=True)
    panel.to_parquet(folder/'daily.parquet', index=False, compression='zstd')
    names = [s+'.json' for s in SYMBOLS]+['daily.parquet', 'calendar.parquet']
    save(receipt, dict(schema='yahoo-shared-daily-etf-v1', retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                      symbols=list(SYMBOLS), start='2006-01-01', end_exclusive='2026-01-01', rows=len(panel), coverage=checks,
                      calendar_package=importlib.metadata.version('exchange_calendars'), calendar='XNYS regular sessions',
                      file_sha256={n:sha(folder/n) for n in names}, source='Yahoo public chart endpoint',
                      raw_metadata_not_historical_features=True, prices='Yahoo quote OHLC plus adjclose; quote is not asserted unadjusted. Adjusted OHLC=quote OHLC*(adjclose/quote close).',
                      convention='Synthetic total-return units using vendor backward adjustments; not a point-in-time adjustment archive or actual dividend-pay-date cash account.',
                      source_definition='https://help.yahoo.com/kb/SLN28256.html', payload_bytes=sum((folder/(s+'.json')).stat().st_size for s in SYMBOLS),
                      strategy_returns_computed=0))
    print(json.dumps({'status':'completed','rows':len(panel),'receipt':str(receipt)}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    acquire(parser.parse_args().output)
