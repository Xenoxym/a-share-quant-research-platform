"""One causal, serializable reducer for historical and streaming simulation.

OHLC execution is an explicit proxy: adverse stop before target; a trailing
level derived from this completed bar takes effect only on subsequent bars.
Economic execution and strategy knowledge are separate books. Every market bar
queues a cumulative account observation, including when it produces no fill.
Strategy orders reserve observed cash immediately; an older observation keeps
later strategy reservations. Unknown fills, cancellations, funding and prices
therefore cannot change a decision before their declared observation clock.
No exchange client, credentials, order submission or real cancellation exists.
"""
from copy import deepcopy
from decimal import Decimal
import math
import pandas as pd
from .contracts import identity, iso, timestamp, validate_design

BAR_FIELDS = {'symbol', 'venue', 'instrument', 'quote_currency', 'open_time', 'close_time',
              'available_at', 'retrieved_at', 'available_at_basis', 'open', 'high', 'low',
              'close', 'volume', 'quote_volume', 'taker_buy_quote_volume'}
TIME_FIELDS = ('open_time', 'close_time', 'available_at', 'retrieved_at')
EPS = 1e-9


def _bps_price(price, bps):
    """Decimal price thresholds avoid turning an exact touch into a miss."""
    return float(Decimal(str(price)) * (Decimal(1) + Decimal(str(bps)) / Decimal(10000)))


def _weighted_price(old_price, old_qty, price, qty):
    oq, nq = Decimal(str(old_qty)), Decimal(str(qty))
    return float((Decimal(str(old_price)) * oq + Decimal(str(price)) * nq) / (oq + nq))


def normalize_bar(value, design):
    if not isinstance(value, dict) or not BAR_FIELDS <= set(value):
        raise ValueError('Complete market/time/volume bar identity required')
    bar = {k: value[k] for k in BAR_FIELDS}
    for key in TIME_FIELDS:
        if isinstance(bar[key], pd.Timestamp):
            bar[key] = bar[key].isoformat()
        bar[key] = iso(timestamp(bar[key]))
    for key in ('open', 'high', 'low', 'close', 'volume', 'quote_volume', 'taker_buy_quote_volume'):
        if key in {'quote_volume', 'taker_buy_quote_volume'} and (bar[key] is None or pd.isna(bar[key])):
            if any(a['family'] == 'rebound_long' for a in design['accounts']):
                raise ValueError('NOT_EVALUATED: rebound_long requires observed quote and taker-buy volume')
            bar[key] = None
            continue
        if isinstance(bar[key], bool):
            raise ValueError('Finite numeric bar values required')
        bar[key] = float(bar[key])
        if not math.isfinite(bar[key]) or bar[key] < (EPS if key in {'open', 'high', 'low', 'close'} else 0):
            raise ValueError('Finite nonnegative volume and positive prices required')
    if not bar['low'] <= min(bar['open'], bar['close']) <= max(bar['open'], bar['close']) <= bar['high']:
        raise ValueError('Invalid OHLC path bounds')
    if bar['taker_buy_quote_volume'] is not None and bar['quote_volume'] is not None and bar['taker_buy_quote_volume'] > bar['quote_volume'] + EPS:
        raise ValueError('Aggressor volume exceeds total')
    if bar['quote_volume'] is not None and (bar['volume'] == 0) != (bar['quote_volume'] == 0):
        raise ValueError('Quantity and quote volume disagree')
    market, policy = design['market'], design['data_policy']
    if bar['symbol'] not in market['symbols'] or any(bar[k] != market[k] for k in ('venue', 'quote_currency')) or bar['instrument'] != market['instrument'][bar['symbol']]:
        raise ValueError('Bar market identity differs from frozen design')
    op, close, avail, retrieved = [timestamp(bar[k]) for k in TIME_FIELDS]
    if close - op != policy['interval_seconds'] or avail < close or retrieved < close:
        raise ValueError('Unclosed, reversed or wrong-interval bar refused')
    if bar['available_at_basis'] != policy['available_at_basis']:
        raise ValueError('Availability basis differs')
    if policy['available_at_basis'] == 'historical_close_plus_latency':
        if avail != close + policy['publication_latency_seconds']:
            raise ValueError('Historical availability must equal close plus declared latency')
    elif retrieved < avail:
        raise ValueError('Observed arrival cannot follow retrieval')
    if value.get('source_interval_complete', True) is not True:
        raise ValueError('Incomplete source interval refused')
    return bar


def new_state(design, account_id):
    design = validate_design(design)
    accounts = [x for x in design['accounts'] if x['id'] == account_id]
    if len(accounts) != 1:
        raise ValueError('Account is absent from frozen design')
    source_hash = identity(design)
    design['accounts'] = accounts
    return dict(schema='crypto-event-state-v2-observed-account', design=design, design_hash=identity(design), source_design_hash=source_hash,
                account=accounts[0], cash=float(design['risk']['initial_cash']), positions={}, pending={},
                history={}, marks={}, valuation_marks={}, latest={}, last_sort_key=None, cooldown={}, entered=[], publication_queue=[], commands=[], command_ids=[],
                order_sequence=0, automatic_order_sequence=0, fill_sequence=0, orders=[], fills=[], funding=[], equity=[],
                observed=dict(cash=float(design['risk']['initial_cash']), positions={}, pending={}, entered=[], cooldown={}),
                account_observation_queue=[], account_observation_sequence=0, account_observation_barrier=0.,
                observed_account_sequence=0, command_cooldown={},
                missing_intervals=0, stale_observations=0, insolvency_deficit=0.,
                fees_paid=0., funding_paid=0., cancelled_orders=0, seen_rows=0, accounting_sequence=0, finalized=False,
                evaluation_rows={s:0 for s in design['market']['symbols']})


def _check_state(state):
    if state.get('schema') != 'crypto-event-state-v2-observed-account' or state.get('design_hash') != identity(state['design']):
        raise ValueError('State contract changed; resume requires original identity')
    if state['account'] not in state['design']['accounts']:
        raise ValueError('State account changed')


def _equity(state, *, valuation=False):
    book = state if valuation else state['observed']
    value = book['cash']
    for symbol, pos in book['positions'].items():
        mark = state['valuation_marks' if valuation else 'marks'][symbol]['price']
        value += pos['qty'] * mark if pos['direction'] == 1 else max(0., pos['collateral'] + pos['qty'] * (pos['entry_price'] - mark))
    return value


def _reserved(state):
    return sum(order['reserved_cash'] for order in state['pending'].values())


def _gross(state, *, valuation=False):
    book = state if valuation else state['observed']
    marks = state['valuation_marks'] if valuation else state['marks']
    return sum(pos['qty'] * marks[s]['price'] for s, pos in book['positions'].items())


def _order_event(state, order, status, at, reason):
    order['event_sequence'] = order.get('event_sequence', 0) + 1
    state['orders'].append(dict(id=f"{order['order_id']}:{order['event_sequence']}",
        order_id=order['order_id'], account_id=state['account']['id'], timestamp=iso(at),
        symbol=order['symbol'], direction=order['direction'], action=order['action'],
        status=status, reason=reason, qty=order['qty'], remaining_qty=order['remaining_qty'],
        decision_at=iso(order['decision_at']), eligible_at=iso(order['eligible_at']),
        expires_at=iso(order['expires_at']), order_type=order['order_type'], limit_price=order['limit_price']))


def _cancel(state, symbol, at, reason):
    order = state['pending'].pop(symbol, None)
    if order:
        _order_event(state, order, 'cancelled', at, reason)
        state['cancelled_orders'] += 1


def _request_cancel(state, symbol, at, reason):
    """A known cancellation request does not guess an unobserved fill/ack."""
    known = state['observed']['pending'].get(symbol)
    if known is not None:
        known['cancel_requested'] = True
    _cancel(state, symbol, at, reason)
    # The next market-bar account observation confirms the remaining reservation.


def _queue_account_observation(state, bar):
    """All bars, including no-fill bars, publish the same cumulative account shape.

    Preserve chronological accounting if observed-arrival timestamps reorder:
    a later cumulative snapshot waits for every preceding market bar's arrival.
    """
    state['account_observation_sequence'] += 1
    available = max(state['account_observation_barrier'], timestamp(bar['available_at']))
    state['account_observation_barrier'] = available
    state['account_observation_queue'].append(dict(
        sequence=state['account_observation_sequence'], available_at=available,
        strategy_order_sequence=state['order_sequence'],
        book=deepcopy({k:state[k] for k in ('cash', 'positions', 'pending', 'entered', 'cooldown')})))


def _apply_account_observation(state, event):
    if event['sequence'] != state['observed_account_sequence'] + 1:
        raise ValueError('Account observations cannot skip unknown earlier results')
    old, book = state['observed'], event['book']
    # Orders are known immediately when the strategy submits them. An older
    # account snapshot must not erase these newer capital reservations.
    for symbol, order in old['pending'].items():
        if order['creation_sequence'] > event['strategy_order_sequence']:
            book['pending'][symbol] = order
    # Published trailing intentions never regress when an older account fact
    # arrives; fills/quantities/collateral still come only from the snapshot.
    for symbol, pos in book['positions'].items():
        prior = old['positions'].get(symbol)
        if prior and prior['position_id'] == pos['position_id']:
            bound = max if pos['direction'] == 1 else min
            for key in ('extreme', 'stop_price'):
                pos[key] = bound(pos[key], prior[key])
            pos['protection_at'] = max(pos.get('protection_at', 0), prior.get('protection_at', 0))
    state['observed'] = book
    state['observed_account_sequence'] = event['sequence']


def reduce_command(state, command):
    """Only explicit simulated cancellations are supported; all live actions fail."""
    _check_state(state)
    if not isinstance(command, dict) or set(command) != {'kind', 'mode', 'symbol', 'at', 'reason'} or command['mode'] != 'simulation_only' or command['kind'] != 'cancel_pending':
        raise ValueError('Only simulated cancel_pending is supported; live/order/withdrawal refused')
    at = timestamp(command['at'])
    if state['last_sort_key'] and at < state['last_sort_key'][0]:
        raise ValueError('Cancellation cannot be backdated')
    if command['symbol'] not in state['design']['market']['symbols']:
        raise ValueError('Unknown cancellation symbol')
    command_id = identity(command)
    if command_id not in state['command_ids']:
        state['commands'].append(deepcopy(command))
        state['command_ids'].append(command_id)
    return state


def _new_order(state, symbol, direction, action, qty, now, price, *, reason, order_type='market', reserved=0.):
    if action == 'entry':
        state['order_sequence'] += 1
        sequence, prefix = state['order_sequence'], 'entry'
    else:
        state['automatic_order_sequence'] += 1
        sequence, prefix = state['automatic_order_sequence'], 'exit'
    duration = state['design']['data_policy']['interval_seconds']
    ttl = state['account']['parameters']['order_ttl_bars']
    order = dict(order_id=f"{state['account']['id']}-{prefix}{sequence:07d}", symbol=symbol,
        direction=direction, action=action, qty=qty, remaining_qty=qty, decision_at=now, eligible_at=now,
        expires_at=now + ttl * duration, order_type=order_type, limit_price=price, reserved_cash=reserved,
        creation_sequence=sequence if action == 'entry' else 0)
    _order_event(state, order, 'created', now, reason)
    return order


def _fill_record(state, order, bar, qty, price, fee, *, entry_price, collateral, deficit, reason):
    state['fill_sequence'] += 1
    state['accounting_sequence'] += 1
    state['fills'].append(dict(id=f"{state['account']['id']}-f{state['fill_sequence']:07d}",
        order_id=order['order_id'], account_id=state['account']['id'], symbol=bar['symbol'], sequence=state['accounting_sequence'],
        action=order['action'], direction=order['direction'], qty=qty, price=price, fee=fee,
        entry_price=entry_price, collateral=collateral, insolvency_deficit=deficit,
        timestamp=bar['close_time'] if reason not in {'entry', 'time_exit', 'time_exit_residual', 'stop_loss_residual'} else bar['open_time'],
        observed_at=bar['available_at'], bar_open_time=bar['open_time'], decision_at=iso(order['decision_at']),
        eligible_at=iso(order['eligible_at']), order_type=order['order_type'], limit_price=order['limit_price'], reason=reason))
    state['fees_paid'] += fee
    order['remaining_qty'] = max(0., order['remaining_qty'] - qty)
    _order_event(state, order, 'filled' if order['remaining_qty'] <= EPS else 'partially_filled',
                 timestamp(bar['available_at']), reason)


def _entry(state, order, bar, capacity):
    direction = order['direction']
    account, risk = state['account'], state['design']['risk']
    if order['order_type'] == 'limit':
        limit = order['limit_price']
        if direction == 1 and bar['low'] > limit or direction == -1 and bar['high'] < limit:
            return 0.
        raw = min(bar['open'], limit) if direction == 1 else max(bar['open'], limit)
        slipped = _bps_price(raw, direction * account['slippage_bps'])
        price = min(limit, slipped) if direction == 1 else max(limit, slipped)
    else:
        price = _bps_price(bar['open'], direction * account['slippage_bps'])
    coefficient = (1 if direction == 1 else risk['short_collateral_ratio']) + account['fee_bps'] / 10000
    other_reservations = _reserved(state) - order['reserved_cash']
    # Entry quantity/capital was reserved at decision time. Intrabar outcomes of
    # an earlier alphabetic symbol must never resize another asset's old order.
    qty = min(order['remaining_qty'], capacity, max(0., min(order['reserved_cash'], state['cash'] - other_reservations)) / (price * coefficient))
    if qty <= EPS:
        return 0.
    fee = qty * price * account['fee_bps'] / 10000
    collateral = qty * price * risk['short_collateral_ratio'] if direction == -1 else 0.
    state['cash'] -= (qty * price if direction == 1 else collateral) + fee
    symbol = bar['symbol']
    pos = state['positions'].get(symbol)
    if pos:
        new_qty = pos['qty'] + qty
        pos['entry_price'] = _weighted_price(pos['entry_price'], pos['qty'], price, qty)
        pos['qty'] = new_qty
        pos['collateral'] += collateral
    else:
        pos = dict(qty=qty, direction=direction, entry_price=price, collateral=collateral, position_id=order['order_id'],
                   entry_at=timestamp(bar['open_time']), decision_at=order['decision_at'],
                   extreme=price, stop_price=_bps_price(price, -direction * account['parameters']['stop_loss_bps']),
                   partial_taken=False, funding_at=timestamp(bar['open_time']))
        state['positions'][symbol] = pos
    if order['order_type'] == 'limit' and (direction == 1 and bar['open'] > order['limit_price'] or direction == -1 and bar['open'] < order['limit_price']):
        # OHLC cannot prove that this bar's favorable extreme followed an
        # intrabar limit fill. Keep adverse protection, defer profit targets.
        pos['target_blocked_until'] = timestamp(bar['close_time'])
    _fill_record(state, order, bar, qty, price, fee, entry_price=price, collateral=collateral, deficit=0., reason='entry')
    order['reserved_cash'] = max(0., order['reserved_cash'] - (qty * price if direction == 1 else collateral) - fee)
    if order['remaining_qty'] <= EPS:
        state['pending'].pop(symbol, None)
    if symbol not in state['entered']:
        state['entered'].append(symbol)
    return qty


def _exit(state, bar, raw_price, quantity, reason, decision_at):
    symbol = bar['symbol']
    pos, account = state['positions'][symbol], state['account']
    qty = min(quantity, pos['qty'])
    price = _bps_price(raw_price, -pos['direction'] * account['slippage_bps'])
    fee = qty * price * account['fee_bps'] / 10000
    collateral = pos['collateral'] * qty / pos['qty']
    proceeds = qty * price - fee if pos['direction'] == 1 else collateral + qty * (pos['entry_price'] - price) - fee
    # Isolated collateral limited liability is a disclosed model assumption.
    deficit = max(0., -proceeds)
    state['cash'] += max(0., proceeds)
    state['insolvency_deficit'] += deficit
    order = _new_order(state, symbol, pos['direction'], 'exit', qty, decision_at, 0., reason=reason)
    _fill_record(state, order, bar, qty, price, fee, entry_price=pos['entry_price'], collateral=collateral, deficit=deficit, reason=reason)
    pos['qty'] -= qty
    pos['collateral'] -= collateral
    _cancel(state, symbol, timestamp(bar['available_at']), 'exit_stops_additional_entry')
    if pos['qty'] <= EPS:
        del state['positions'][symbol]
        state['cooldown'][symbol] = timestamp(bar['available_at']) + account['parameters']['cooldown_bars'] * state['design']['data_policy']['interval_seconds']
    return qty


def _protect(state, bar, capacity):
    symbol = bar['symbol']
    pos = state['positions'].get(symbol)
    if pos is None or state['account']['family'] == 'buy_hold':
        return 0.
    a, p = state['account'], state['account']['parameters']
    direction, entry, stop = pos['direction'], pos['entry_price'], pos['stop_price']
    raw = None
    reason, portion = 'stop_loss', 1.
    if direction == -1:
        liquidation = entry + max(0., pos['collateral']) / pos['qty']
        stop = min(stop, liquidation)
    if pos.get('stop_triggered'):
        raw, reason = bar['open'], 'stop_loss_residual'
    elif pos.get('time_exit_triggered'):
        raw, reason = bar['open'], 'time_exit_residual'
    elif timestamp(bar['open_time']) >= pos['entry_at'] + p['max_holding_bars'] * state['design']['data_policy']['interval_seconds']:
        # A precommitted time exit is due at the open, before this bar's later
        # high/low path. A prior triggered stop remains first in the queue.
        pos['time_exit_triggered'] = True
        raw, reason = bar['open'], 'time_exit'
    elif bar['volume'] > 0 and direction == 1 and bar['low'] <= stop:
        raw = min(bar['open'], stop)
    elif bar['volume'] > 0 and direction == -1 and bar['high'] >= stop:
        raw = max(bar['open'], stop)
    elif (a['family'] != 'buy_hold' and a['exit_policy'] in {'fixed_target', 'partial_trailing'}
          and bar['volume'] > 0 and not pos['partial_taken']
          and timestamp(bar['open_time']) >= pos.get('target_blocked_until', 0)):
        target = _bps_price(entry, direction * p['take_profit_bps'])
        if direction == 1 and bar['high'] >= target or direction == -1 and bar['low'] <= target:
            raw, reason = target, 'target'
            if a['exit_policy'] == 'partial_trailing':
                portion, reason = p['partial_fraction'], 'partial_target'
    if raw is None:
        return 0.
    if reason == 'stop_loss':
        pos['stop_triggered'] = True
    if reason in {'stop_loss', 'stop_loss_residual', 'time_exit', 'time_exit_residual'}:
        # Triggering a protective action does not require remaining fill
        # capacity. Persist it and block additions even when capacity is zero.
        _cancel(state, symbol, timestamp(bar['available_at']), 'protective_trigger_stops_additional_entry')
    requested = pos['qty'] * portion
    if reason == 'partial_target':
        requested = pos.setdefault('partial_remaining', requested)
    qty = min(capacity, requested)
    if qty <= EPS:
        return 0.
    used = _exit(state, bar, raw, qty, reason, max(pos['decision_at'], min(timestamp(bar['open_time']), pos.get('protection_at', pos['entry_at']))))
    if reason == 'partial_target' and symbol in state['positions']:
        remaining = max(0., requested - used)
        state['positions'][symbol]['partial_remaining'] = remaining
        state['positions'][symbol]['partial_taken'] = remaining <= EPS
    return used


def _atr(history, count):
    selected = history[-count:]
    if len(selected) < count:
        return None
    return sum(x['true_range'] for x in selected) / count


def _signal(state, bar, history):
    a, p = state['account'], state['account']['parameters']
    if a['family'] == 'cash':
        return 0
    if a['family'] == 'buy_hold':
        return 1 if bar['symbol'] not in state['observed']['entered'] else 0
    if len(history) < p['lookback_bars']:
        return 0
    prior = history[-p['lookback_bars']:]
    threshold = p['threshold_bps'] / 10000
    if a['family'] == 'breakout_long':
        return int(bar['close'] > _bps_price(max(x['high'] for x in prior), p['threshold_bps']))
    if a['family'] == 'breakdown_short':
        return -int(bar['close'] < _bps_price(min(x['low'] for x in prior), -p['threshold_bps']))
    return int(prior[-1]['close'] < prior[0]['close'] * (1 - threshold)
               and bar['close'] > prior[-1]['close']
               and bar['quote_volume'] > 0 and bar['taker_buy_quote_volume'] / bar['quote_volume'] >= .5)


def _submit_entry(state, bar, direction, now):
    symbol, risk, p = bar['symbol'], state['design']['risk'], state['account']['parameters']
    known = state['observed']
    if symbol in known['positions'] or symbol in known['pending'] or now < max(known['cooldown'].get(symbol, 0), state['command_cooldown'].get(symbol, 0)):
        return
    if len(set(known['positions']) | set(known['pending'])) >= risk['max_positions']:
        return
    equity = _equity(state)
    pending_gross = sum(x['remaining_qty'] * x['limit_price'] for x in known['pending'].values())
    notional = min(equity * risk['allocation_fraction'], max(0., equity * risk['max_gross_fraction'] - _gross(state) - pending_gross))
    price = _bps_price(bar['close'], -direction * p['entry_limit_offset_bps'])
    if p['entry_order_type'] == 'market':
        price = _bps_price(bar['close'], direction * state['account']['slippage_bps'])
    coefficient = (1 if direction == 1 else risk['short_collateral_ratio']) + state['account']['fee_bps'] / 10000
    reserved = min(max(0., known['cash'] - _reserved(known)), notional * coefficient)
    qty = reserved / (price * coefficient)
    if qty > EPS:
        state['pending'][symbol] = _new_order(state, symbol, direction, 'entry', qty, now, price,
            reason=state['account']['family'], order_type=p['entry_order_type'], reserved=reserved)
        known['pending'][symbol] = deepcopy(state['pending'][symbol])


def _publish(state, bar):
    """Deliver one completed bar at its actual or explicitly assumed visibility."""
    symbol, now, close = bar['symbol'], timestamp(bar['available_at']), timestamp(bar['close_time'])
    d, p = state['design'], state['account']['parameters']
    history = state['history'].setdefault(symbol, [])
    if history and timestamp(bar['open_time']) != history[-1]['close_time']:
        history.clear()
        _request_cancel(state, symbol, now, 'visible_missing_bar_gap')
    # Strategy prices have exactly one source: published closed market bars.
    if bar['volume'] > 0 and (symbol not in state['marks'] or close >= state['marks'][symbol]['price_time']):
        state['marks'][symbol] = dict(price=bar['close'], available_at=now, close_time=close, price_time=close)
    start, end = timestamp(d['evaluation']['start']), timestamp(d['evaluation']['end'])
    if start <= now < end and now - close <= d['data_policy']['max_staleness_seconds'] and bar['volume'] > 0:
        direction = _signal(state, bar, history)
        if direction:
            _submit_entry(state, bar, direction, now)
        elif symbol in state['observed']['pending'] and history:
            prior = history[-p['lookback_bars']:]
            pending_direction = state['observed']['pending'][symbol]['direction']
            if pending_direction == 1 and bar['close'] < min(x['low'] for x in prior) or pending_direction == -1 and bar['close'] > max(x['high'] for x in prior):
                _request_cancel(state, symbol, now, 'structure_invalidated')
    prev = history[-1]['close'] if history else bar['open']
    tr = max(bar['high'] - bar['low'], abs(bar['high'] - prev), abs(bar['low'] - prev))
    history.append(dict(open=bar['open'], high=bar['high'], low=bar['low'], close=bar['close'], true_range=tr, close_time=close))
    del history[:-max(p['lookback_bars'], p['atr_bars']) - 1]
    pos = state['observed']['positions'].get(symbol)
    if pos and close > pos['entry_at'] and state['account']['family'] != 'buy_hold':
        direction = pos['direction']
        pos['extreme'] = max(pos['extreme'], bar['high']) if direction == 1 else min(pos['extreme'], bar['low'])
        stop = None
        if state['account']['exit_policy'] == 'partial_trailing' and pos['partial_taken']:
            stop = _bps_price(pos['extreme'], -direction * p['trail_bps'])
        elif state['account']['exit_policy'] == 'atr_trailing':
            atr = _atr(history, p['atr_bars'])
            if atr is not None:
                stop = pos['extreme'] - direction * atr * p['atr_multiple']
        if stop is not None:
            pos['stop_price'] = max(pos['stop_price'], stop) if direction == 1 else min(pos['stop_price'], stop)
            pos['protection_at'] = now
            actual = state['positions'].get(symbol)
            if actual and actual['position_id'] == pos['position_id']:
                actual['stop_price'] = max(actual['stop_price'], stop) if direction == 1 else min(actual['stop_price'], stop)
                actual['protection_at'] = now


def _publish_until(state, until):
    queue = state['publication_queue']
    events = [(timestamp(x['available_at']), 2, x['symbol'], 0, x) for x in queue if timestamp(x['available_at']) <= until]
    events += [(timestamp(x['at']), 1, x['symbol'], 0, x) for x in state['commands'] if timestamp(x['at']) <= until]
    events += [(x['available_at'], 0, '', x['sequence'], x) for x in state['account_observation_queue'] if x['available_at'] <= until]
    for at, kind, symbol, _, event in sorted(events, key=lambda x: x[:4]):
        if kind == 0:
            _apply_account_observation(state, event)
        elif kind == 2:
            _publish(state, event)
        else:
            _request_cancel(state, symbol, at, event['reason'])
            state['command_cooldown'][symbol] = at + max(1, state['account']['parameters']['cooldown_bars']) * state['design']['data_policy']['interval_seconds']
    state['publication_queue'] = [x for x in queue if timestamp(x['available_at']) > until]
    state['commands'] = [x for x in state['commands'] if timestamp(x['at']) > until]
    state['account_observation_queue'] = [x for x in state['account_observation_queue'] if x['available_at'] > until]


def _observe_equity(state, now, symbol):
    d = state['design']
    stale = sorted(s for s in state['positions'] if now - state['valuation_marks'][s]['price_time'] > d['data_policy']['max_staleness_seconds'])
    state['stale_observations'] += bool(stale)
    eq = _equity(state, valuation=True)
    if not math.isfinite(eq) or eq < -EPS or state['cash'] < -EPS:
        raise ArithmeticError('Negative equity/cash or nonfinite account rejected')
    state['equity'].append(dict(timestamp=iso(now), symbol_event=symbol, equity=max(0., eq),
        cash=max(0., state['cash']), reserved_cash=_reserved(state), gross_exposure=_gross(state, valuation=True),
        positions=len(state['positions']), stale_symbols=','.join(stale)))


def reduce_bar(state, value):
    """Consume market bars in open_time/symbol order; release features by available_at.

    Mutates JSON-serializable state. Recent exact duplicates are idempotent;
    conflicting or out-of-order market bars require explicit fresh ordered replay.
    No future bar is exposed to feature computation or trailing-stop updates.
    """
    _check_state(state)
    bar = normalize_bar(value, state['design'])
    return _reduce_normalized(state, bar)


def _reduce_normalized(state, bar):
    symbol, op, close = bar['symbol'], timestamp(bar['open_time']), timestamp(bar['close_time'])
    key, bar_hash = [op, symbol], identity(bar)
    last = state['latest'].get(symbol)
    if last and last['open_time'] == bar['open_time']:
        if last['hash'] == bar_hash:
            return state
        raise ValueError('Conflicting duplicate bar; historical revisions cannot overwrite decisions')
    if state['finalized']:
        raise ValueError('Finalized evaluation cannot accept new bars')
    if state['last_sort_key'] and key < state['last_sort_key']:
        raise ValueError('Out-of-order market bar; explicit ordered replay required')
    if last and op < timestamp(last['close_time']):
        raise ValueError('Overlapping historical market bar refused')
    d = state['design']
    start, end = timestamp(d['evaluation']['start']), timestamp(d['evaluation']['end'])
    if close > end:
        raise ValueError('Market bar exceeds frozen evaluation end')
    # All signals becoming visible at this open precede same-open execution;
    # equal-clock asset competition is alphabetic, independent of future returns.
    _publish_until(state, op)
    gap = last and op != timestamp(last['close_time'])
    if gap:
        state['missing_intervals'] += max(1, round((op - timestamp(last['close_time'])) / d['data_policy']['interval_seconds']))
        # This is a coverage observation only. The strategy learns this gap
        # when the newly received bar is published, never retroactively here.
    capacity = bar['volume'] * d['risk']['max_participation']
    pos = state['positions'].get(symbol)
    if pos and pos['direction'] == -1:
        elapsed = max(0, int((op - pos['funding_at']) / d['data_policy']['interval_seconds']))
        cost = pos['qty'] * bar['open'] * state['account']['funding_bps_per_bar'] / 10000 * elapsed
        if cost:
            pos['collateral'] -= cost
            state['funding_paid'] += cost
            state['accounting_sequence'] += 1
            state['funding'].append(dict(symbol=symbol, timestamp=bar['open_time'], observed_at=bar['available_at'],
                qty=pos['qty'], price=bar['open'], elapsed_bars=elapsed, cost=cost, sequence=state['accounting_sequence']))
        pos['funding_at'] = op
    capacity -= _protect(state, bar, capacity)
    order = state['pending'].get(symbol)
    if order:
        if op >= order['expires_at']:
            _cancel(state, symbol, op, 'expired')
        elif op >= order['eligible_at'] and op >= start and capacity > EPS:
            capacity -= _entry(state, order, bar, capacity)
            capacity -= _protect(state, bar, capacity)
    state['publication_queue'].append(bar)
    # Accounting marks measure the realized market path; only the separate
    # publication queue is visible to strategy/risk decisions.
    if bar['volume'] > 0:
        state['valuation_marks'][symbol] = dict(price=bar['close'], price_time=close)
    _queue_account_observation(state, bar)
    state['latest'][symbol] = dict(open_time=bar['open_time'], close_time=bar['close_time'], hash=bar_hash)
    state['last_sort_key'] = key
    state['seen_rows'] += 1
    if op >= start:
        state['evaluation_rows'][symbol] += 1
        _observe_equity(state, close, symbol)
    return state


def finalize(state):
    """Publish remaining information visible by the end; never synthesize a fill."""
    _check_state(state)
    if not state['finalized']:
        end = timestamp(state['design']['evaluation']['end'])
        _publish_until(state, end)
        for symbol in list(state['pending']):
            _cancel(state, symbol, end, 'evaluation_ended_unfilled')
        _observe_equity(state, end, 'evaluation_end')
        state['finalized'] = True
    return state


def result(state):
    initial = state['design']['risk']['initial_cash']
    evaluation = state['design']['evaluation']
    expected_rows = int((timestamp(evaluation['end']) - timestamp(evaluation['start'])) / state['design']['data_policy']['interval_seconds'])
    missing_rows = {s:max(0,expected_rows-n) for s,n in state['evaluation_rows'].items()}
    peak, drawdown = initial, 0.
    # At a shared clock use the final alphabetic asset observation, not partial
    # intermediate multiasset marks, for account drawdown.
    clock_rows = {row['timestamp']: row for row in state['equity']}
    for row in clock_rows.values():
        peak = max(peak, row['equity'])
        drawdown = min(drawdown, row['equity'] / peak - 1)
    summary = dict(account_id=state['account']['id'], family=state['account']['family'], exit_policy=state['account']['exit_policy'],
        initial_cash=initial, final_equity=_equity(state, valuation=True), net_return=_equity(state, valuation=True) / initial - 1,
        maximum_drawdown=drawdown, fees_paid=state['fees_paid'], funding_paid=state['funding_paid'],
        fill_count=len(state['fills']), open_positions=len(state['positions']), pending_orders=len(state['pending']),
        missing_intervals=state['missing_intervals'], stale_observations=state['stale_observations'],
        coverage_status='complete' if not any(missing_rows.values()) else 'partial_not_no_opportunity',
        missing_market_bars=missing_rows,
        insolvency_deficit=state['insolvency_deficit'], planned_accounts=1, model_fits=0,
        unrealized_collateral_shortfall=sum(max(0., -(p['collateral'] + p['qty'] * (p['entry_price'] - state['valuation_marks'][s]['price']))) for s,p in state['positions'].items() if p['direction']==-1),
        scope='simulation_proxy_not_Kraken_executability', equity_basis='closed_market_bar_marks_no_invented_terminal_fill',
        decision_account_basis='observed_cumulative_account_snapshots_at_or_after_bar_available_at',
        unobserved_account_snapshots=len(state['account_observation_queue']),
        ordering='market_open_then_symbol;publication_available_at_then_symbol', intrabar_policy='stop_before_target_previous_known_trailing_level')
    return dict(summary=summary, equity=state['equity'], orders=state['orders'], fills=state['fills'], funding=state['funding'], state=state)


def replay(bars, design, account_id):
    state = new_state(design, account_id)
    records = bars.to_dict('records') if isinstance(bars, pd.DataFrame) else list(bars)
    normalized = [normalize_bar(x, state['design']) for x in records]
    normalized.sort(key=lambda x: (timestamp(x['open_time']), x['symbol']))
    for bar in normalized:
        _reduce_normalized(state, bar)
    return result(finalize(state))


def run_design(bars, design):
    design = validate_design(design)
    return {a['id']: replay(bars, design, a['id']) for a in design['accounts']}


def audit_ledger(output, design, account_id):
    """Independent cash/quantity/collateral reconstruction from saved execution facts.

    Does not call reducer, entry, exit, protection, or equity calculation helpers.
    Strategy/path equivalence is checked separately by the registered adapter.
    """
    design = validate_design(design)
    account = next(a for a in design['accounts'] if a['id'] == account_id)
    cash, positions, fees, funding_total, deficits = float(design['risk']['initial_cash']), {}, 0., 0., 0.
    events = [(f['sequence'], 1, f) for f in output['fills']]
    events += [(f['sequence'], 0, f) for f in output['funding']]
    orders = {x['order_id']: x for x in output['orders'] if x['status'] == 'created'}
    if len({x[0] for x in events}) != len(events):
        raise ValueError('Duplicate accounting event sequence')
    for _, kind, event in sorted(events):
        symbol = event['symbol']
        if kind == 0:
            expected = event['qty'] * event['price'] * account['funding_bps_per_bar'] / 10000 * event['elapsed_bars']
            if not math.isclose(expected, event['cost'], rel_tol=1e-10, abs_tol=1e-8) or symbol not in positions or positions[symbol]['direction'] != -1:
                raise ValueError('Independent funding reconstruction failed')
            positions[symbol]['collateral'] -= expected
            funding_total += expected
            continue
        f = event
        if f['order_id'] not in orders or f['qty'] <= 0 or f['price'] <= 0:
            raise ValueError('Independent fill/order identity failed')
        if timestamp(f['bar_open_time']) < timestamp(f['eligible_at']):
            raise ValueError('Fill precedes eligible clock')
        q, price, direction = f['qty'], f['price'], f['direction']
        fee = q * price * account['fee_bps'] / 10000
        if not math.isclose(fee, f['fee'], rel_tol=1e-10, abs_tol=1e-8):
            raise ValueError('Independent fee reconstruction failed')
        fees += fee
        if f['action'] == 'entry':
            collateral = q * price * design['risk']['short_collateral_ratio'] if direction == -1 else 0.
            cash -= (q * price if direction == 1 else collateral) + fee
            old = positions.get(symbol)
            if old:
                old['entry_price'] = (old['qty'] * old['entry_price'] + q * price) / (old['qty'] + q)
                old['qty'] += q
                old['collateral'] += collateral
            else:
                positions[symbol] = dict(qty=q, entry_price=price, direction=direction, collateral=collateral)
            if f['order_type'] == 'limit' and (direction == 1 and price > f['limit_price'] + EPS or direction == -1 and price < f['limit_price'] - EPS):
                raise ValueError('Limit price violated')
        elif f['action'] == 'exit':
            old = positions[symbol]
            if q > old['qty'] + EPS or direction != old['direction']:
                raise ValueError('Position oversold or wrong direction')
            collateral = old['collateral'] * q / old['qty']
            proceeds = q * price - fee if direction == 1 else collateral + q * (old['entry_price'] - price) - fee
            deficit = max(0., -proceeds)
            cash += max(0., proceeds)
            deficits += deficit
            if not math.isclose(deficit, f['insolvency_deficit'], abs_tol=1e-8):
                raise ValueError('Undisclosed isolated shortfall')
            old['qty'] -= q
            old['collateral'] -= collateral
            if old['qty'] <= EPS:
                del positions[symbol]
        else:
            raise ValueError('Unknown fill action')
        if cash < -1e-7:
            raise ValueError('Independent cash reconstruction became negative')
    terminal = output['state']
    if set(positions) != set(terminal['positions']):
        raise ValueError('Independent terminal positions differ')
    equity = cash
    for s, p in positions.items():
        saved = terminal['positions'][s]
        if any(not math.isclose(p[k], saved[k], rel_tol=1e-10, abs_tol=1e-7) for k in ('qty', 'entry_price', 'collateral')):
            raise ValueError('Independent quantity/collateral differs')
        mark = terminal['valuation_marks'][s]['price']
        equity += p['qty'] * mark if p['direction'] == 1 else max(0., p['collateral'] + p['qty'] * (p['entry_price'] - mark))
    for actual, expected in [(cash, terminal['cash']), (equity, output['summary']['final_equity']),
                             (fees, output['summary']['fees_paid']), (funding_total, output['summary']['funding_paid']),
                             (deficits, output['summary']['insolvency_deficit'])]:
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-7):
            raise ValueError('Independent cash/equity/cost reconstruction differs')
    return dict(verified=True, account_id=account_id, independent_cash= cash, independent_equity=equity, fills=len(output['fills']))
