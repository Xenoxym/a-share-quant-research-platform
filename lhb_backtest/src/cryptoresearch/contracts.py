"""Strict frozen contracts for the shared historical/streaming simulator."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import re

SCHEMA = 'crypto-event-design-v1'
FAMILIES = ('rebound_long', 'breakout_long', 'breakdown_short', 'cash', 'buy_hold')
EXITS = ('fixed_target', 'partial_trailing', 'atr_trailing', 'time_exit')
BASES = ('historical_close_plus_latency', 'observed_arrival')
PARAMETERS = {'lookback_bars', 'threshold_bps', 'atr_bars', 'stop_loss_bps',
              'take_profit_bps', 'partial_fraction', 'trail_bps', 'atr_multiple',
              'max_holding_bars', 'order_ttl_bars', 'cooldown_bars',
              'entry_limit_offset_bps', 'entry_order_type'}


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError('UTC timestamp string required')
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
        raise ValueError('Explicit UTC timestamp required')
    return result.timestamp()


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace('+00:00', 'Z')


def _keys(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('Exact ' + label + ' fields required')


def _number(value, low, high, label, integer=False):
    if type(value) not in ((int,) if integer else (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('Bounded finite ' + label + ' required')


def validate_design(value):
    _keys(value, {'schema', 'mode', 'study_scope', 'market', 'evaluation', 'data_policy', 'risk', 'accounts'}, 'design')
    if value['schema'] != SCHEMA or value['mode'] != 'simulation_only':
        raise ValueError('Only versioned simulation_only execution is supported; live actions refused')
    if value['study_scope'] not in {'seen_case_development', 'synthetic_engine_validation', 'forward_simulation'}:
        raise ValueError('Explicit seen/development/simulation scope required')
    market = value['market']
    _keys(market, {'symbols', 'venue', 'instrument', 'quote_currency'}, 'market')
    symbols = market['symbols']
    if not isinstance(symbols, list) or not 1 <= len(symbols) <= 32 or len(symbols) != len(set(symbols)):
        raise ValueError('Finite unique market symbols required')
    if not isinstance(market['instrument'], dict) or set(market['instrument']) != set(symbols):
        raise ValueError('Exact symbol to instrument mapping required')
    if any(not isinstance(x, str) or not re.fullmatch('[A-Za-z0-9._/-]{1,40}', x) for x in [*symbols, market['venue'], *market['instrument'].values(), market['quote_currency']]):
        raise ValueError('Explicit bounded market identity required')
    _keys(value['evaluation'], {'start', 'end'}, 'evaluation')
    start, end = [timestamp(value['evaluation'][x]) for x in ('start', 'end')]
    if not start < end or end - start > 366 * 86400:
        raise ValueError('Finite evaluation window required')
    policy = value['data_policy']
    _keys(policy, {'interval_seconds', 'available_at_basis', 'publication_latency_seconds', 'max_staleness_seconds'}, 'data policy')
    _number(policy['interval_seconds'], 1, 86400, 'bar interval', True)
    _number(policy['publication_latency_seconds'], 0, 86400, 'publication latency', True)
    _number(policy['max_staleness_seconds'], policy['interval_seconds'], 86400 * 7, 'staleness limit', True)
    if policy['available_at_basis'] not in BASES:
        raise ValueError('Historical assumed availability and observed arrival must be distinguished')
    risk = value['risk']
    _keys(risk, {'initial_cash', 'max_gross_fraction', 'max_positions', 'allocation_fraction', 'max_participation', 'short_collateral_ratio', 'short_model'}, 'risk')
    for key, lo, hi in [('initial_cash', 1, 1e9), ('max_gross_fraction', .001, 1), ('allocation_fraction', .001, 1), ('max_participation', .000001, 1), ('short_collateral_ratio', 1, 10)]:
        _number(risk[key], lo, hi, key)
    _number(risk['max_positions'], 1, len(symbols), 'positions', True)
    if risk['short_model'] != 'isolated_collateral_limited_liability_proxy':
        raise ValueError('Explicit simulated collateral model required, not exchange executability')
    accounts = value['accounts']
    if not isinstance(accounts, list) or not 1 <= len(accounts) <= 128:
        raise ValueError('One to 128 counted accounts required')
    names = set()
    for account in accounts:
        _keys(account, {'id', 'family', 'exit_policy', 'parameters', 'fee_bps', 'slippage_bps', 'funding_bps_per_bar'}, 'account')
        name = account['id']
        if not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9_-]{1,80}', name) or name in names:
            raise ValueError('Unique account identifiers required')
        names.add(name)
        if account['family'] not in FAMILIES or account['exit_policy'] not in EXITS:
            raise ValueError('Unknown fixed strategy family or exit policy')
        for key in ('fee_bps', 'slippage_bps', 'funding_bps_per_bar'):
            _number(account[key], 0, 1000, key)
        p = account['parameters']
        _keys(p, PARAMETERS, 'fixed strategy parameter')
        for key in ('lookback_bars', 'atr_bars', 'max_holding_bars', 'order_ttl_bars'):
            _number(p[key], 1, 100000, key, True)
        _number(p['cooldown_bars'], 0, 100000, 'cooldown', True)
        for key in ('threshold_bps', 'entry_limit_offset_bps'):
            _number(p[key], 0, 5000, key)
        for key in ('stop_loss_bps', 'take_profit_bps', 'trail_bps'):
            _number(p[key], .01, 9000, key)
        _number(p['partial_fraction'], .001, .999, 'partial fraction')
        _number(p['atr_multiple'], .01, 100, 'ATR multiple')
        if p['entry_order_type'] not in {'market', 'limit'}:
            raise ValueError('Explicit market or limit entry required')
    return deepcopy(value)


def example_design():
    """Small complete example; a contract example does not authorize a run."""
    parameters = dict(lookback_bars=3, threshold_bps=10, atr_bars=3,
                      stop_loss_bps=200, take_profit_bps=400, partial_fraction=.5,
                      trail_bps=150, atr_multiple=2, max_holding_bars=60,
                      order_ttl_bars=3, cooldown_bars=3, entry_limit_offset_bps=20,
                      entry_order_type='market')
    return validate_design(dict(schema=SCHEMA, mode='simulation_only', study_scope='synthetic_engine_validation',
        market=dict(symbols=['BTC'], venue='binance_spot', instrument={'BTC':'BTCUSDT'}, quote_currency='USDT'),
        evaluation=dict(start='2026-11-10T00:00:00Z', end='2026-11-10T01:00:00Z'),
        data_policy=dict(interval_seconds=60, available_at_basis=BASES[0], publication_latency_seconds=60, max_staleness_seconds=180),
        risk=dict(initial_cash=10000, max_gross_fraction=1, max_positions=1, allocation_fraction=.5,
                  max_participation=.1, short_collateral_ratio=1, short_model='isolated_collateral_limited_liability_proxy'),
        accounts=[dict(id='breakout-fixed', family='breakout_long', exit_policy='fixed_target', parameters=parameters,
                       fee_bps=10, slippage_bps=10, funding_bps_per_bar=0)]))
