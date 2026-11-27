"""Synthetic counterexamples for shared causal event execution and accounting."""
from copy import deepcopy
import json
import pytest
import pandas as pd
from src.cryptoresearch.contracts import example_design, iso, timestamp, validate_design
from src.cryptoresearch.engine import new_state, reduce_bar, reduce_command, finalize, result, replay, audit_ledger


def design(family='breakout_long', exit_policy='fixed_target', **parameters):
    d = example_design()
    a = d['accounts'][0]
    a.update(family=family, exit_policy=exit_policy, fee_bps=10, slippage_bps=0)
    a['parameters'].update(lookback_bars=2, atr_bars=2, threshold_bps=0,
                           stop_loss_bps=500, take_profit_bps=1000,
                           max_holding_bars=100, cooldown_bars=3, **parameters)
    return d


def bars(prices, *, symbol='BTC', volumes=None, start=0, lows=None, highs=None):
    base = timestamp('2026-11-10T00:00:00Z')
    records = []
    for i, price in enumerate(prices):
        op = base + (i + start) * 60
        volume = volumes[i] if volumes is not None else 10000.
        records.append(dict(symbol=symbol, venue='binance_spot', instrument=symbol + 'USDT', quote_currency='USDT',
            open_time=iso(op), close_time=iso(op + 60), available_at=iso(op + 120), retrieved_at='2026-11-16T00:00:00Z',
            available_at_basis='historical_close_plus_latency', open=price, high=highs[i] if highs else price + .1,
            low=lows[i] if lows else price - .1, close=price, volume=volume, quote_volume=price * volume,
            taker_buy_quote_volume=price * volume * .6))
    return records


def test_actual_fees_reconcile_cash_and_independent_position_audit():
    d = design('buy_hold')
    output = replay(bars([100.] * 8), d, 'breakout-fixed')
    assert output['summary']['fill_count'] == 1
    assert output['summary']['fees_paid'] > 0
    assert output['summary']['final_equity'] == pytest.approx(10000 - output['summary']['fees_paid'])
    assert audit_ledger(output, d, 'breakout-fixed')['verified']
    broken = deepcopy(output)
    broken['fills'][0]['fee'] = 0
    with pytest.raises(ValueError, match='fee'):
        audit_ledger(broken, d, 'breakout-fixed')


def test_true_buy_hold_never_exits_due_to_stop_target_or_holding_limit():
    d = design('buy_hold', 'atr_trailing')
    d['accounts'][0]['parameters']['max_holding_bars'] = 1
    output = replay(bars([100.,100.,100.,200.,20.,10.,5.]), d, 'breakout-fixed')
    assert output['fills'] and all(f['action'] == 'entry' for f in output['fills'])
    assert output['summary']['open_positions'] == 1


def test_simulated_cancellation_waits_for_its_clock_and_duplicate_is_idempotent():
    d = design('buy_hold')
    rows = bars([100.] * 6)
    state = new_state(d, 'breakout-fixed')
    for row in rows[:2]: reduce_bar(state, row)
    command = dict(kind='cancel_pending', mode='simulation_only', symbol='BTC',
                   at='2026-11-10T00:03:00Z', reason='explicit simulated cancellation')
    reduce_command(state, command); reduce_command(state, command)
    assert len(state['commands']) == 1
    # The market open at 00:02 is before the cancel, so the old order may fill.
    reduce_bar(state, rows[2])
    assert state['fills'] and state['fills'][0]['bar_open_time'] == '2026-11-10T00:02:00Z'


def test_price_only_observed_feed_is_warmup_and_flow_missing_is_not_no_signal():
    d = design('breakout_long')
    d['data_policy']['available_at_basis'] = 'observed_arrival'
    rows = bars([100.,100.,103.,104.])
    for row in rows:
        row.update(available_at_basis='observed_arrival', available_at='2026-11-10T00:10:00Z',
                   retrieved_at='2026-11-10T00:10:00Z', quote_volume=None, taker_buy_quote_volume=float('nan'))
    output = replay(rows, d, 'breakout-fixed')
    assert output['fills'] == []  # One later warmup arrival is not historical arrival.
    d['accounts'][0]['family'] = 'rebound_long'
    with pytest.raises(ValueError, match='NOT_EVALUATED'):
        replay(rows, d, 'breakout-fixed')


def test_closed_bar_delay_never_fills_signal_bar_or_unavailable_next_open():
    d = design('buy_hold')
    output = replay(bars([100., 1000., 110., 111., 112.]), d, 'breakout-fixed')
    entry = next(f for f in output['fills'] if f['action'] == 'entry')
    assert timestamp(entry['bar_open_time']) == timestamp('2026-11-10T00:02:00Z')
    assert entry['price'] == 110
    assert timestamp(entry['bar_open_time']) >= timestamp(entry['eligible_at'])


def test_historical_and_json_restarted_stream_use_same_reducer():
    d = design('buy_hold')
    stream = bars([100., 100., 102., 99., 104., 103., 100., 100.])
    state = new_state(d, 'breakout-fixed')
    for row in stream[:4]:
        reduce_bar(state, row)
    state = json.loads(json.dumps(state))
    for row in stream[4:]:
        reduce_bar(state, row)
    actual = result(finalize(state))
    assert actual == replay(stream, d, 'breakout-fixed')


def test_duplicates_conflicts_order_and_live_refusal():
    d = design('buy_hold')
    stream = bars([100., 101., 102.])
    state = new_state(d, 'breakout-fixed')
    reduce_bar(state, stream[0])
    before = deepcopy(state)
    reduce_bar(state, stream[0])
    assert state == before
    changed = deepcopy(stream[0]); changed['volume'] += 1
    with pytest.raises(ValueError, match='Conflicting'):
        reduce_bar(state, changed)
    reduce_bar(state, stream[2])
    with pytest.raises(ValueError, match='Out-of-order'):
        reduce_bar(state, stream[1])
    d['mode'] = 'live'
    with pytest.raises(ValueError, match='simulation_only'):
        validate_design(d)
    with pytest.raises(ValueError, match='live'):
        reduce_command(state, dict(kind='withdraw', mode='live', symbol='BTC', at=stream[2]['available_at'], reason='test'))


@pytest.mark.parametrize('field,value', [('close', float('nan')), ('open', -1), ('volume', float('inf')),
                                      ('available_at', '2026-11-09T00:00:00Z'), ('available_at_basis', 'retrieved_at')])
def test_nonfinite_unclosed_and_wrong_clocks_fail(field, value):
    d = design(); row = bars([100.])[0]; row[field] = value
    with pytest.raises(ValueError):
        replay([row], d, 'breakout-fixed')


def test_zero_volume_and_untouched_limit_never_fill():
    d = design('buy_hold')
    assert replay(bars([100.] * 8, volumes=[0.] * 8), d, 'breakout-fixed')['fills'] == []
    d['accounts'][0]['parameters'].update(entry_order_type='limit', entry_limit_offset_bps=1000)
    output = replay(bars([100.] * 8), d, 'breakout-fixed')
    assert output['fills'] == []
    assert any(o['reason'] == 'expired' for o in output['orders'])


def test_volume_partial_fills_share_cap_and_fees_are_reserved():
    d = design('buy_hold')
    d['risk'].update(initial_cash=100, allocation_fraction=1, max_participation=.1)
    d['accounts'][0]['parameters']['order_ttl_bars'] = 4
    output = replay(bars([10.] * 8, volumes=[10.] * 8), d, 'breakout-fixed')
    entries = [x for x in output['fills'] if x['action'] == 'entry']
    assert len(entries) == 4 and all(x['qty'] <= 1 for x in entries)
    assert output['state']['cash'] >= 0
    assert audit_ledger(output, d, 'breakout-fixed')['verified']


def test_shared_cash_uses_fixed_symbol_order():
    d = design('buy_hold')
    d['market']['symbols'] = ['ETH', 'BTC']
    d['market']['instrument'] = {'BTC':'BTCUSDT', 'ETH':'ETHUSDT'}
    d['risk'].update(allocation_fraction=1, max_positions=1)
    rows = bars([100.] * 5, symbol='ETH') + bars([100.] * 5, symbol='BTC')
    output = replay(rows, d, 'breakout-fixed')
    assert {x['symbol'] for x in output['fills']} == {'BTC'}
    assert output['state']['cash'] >= 0


def test_missing_bar_cancels_order_and_never_forward_fills():
    d = design('buy_hold')
    d['accounts'][0]['parameters'].update(entry_order_type='limit',entry_limit_offset_bps=1000,order_ttl_bars=20)
    rows = bars([100.] * 8)
    output = replay([x for i, x in enumerate(rows) if i not in (2, 3)], d, 'breakout-fixed')
    assert output['summary']['missing_intervals'] == 2
    assert any(x['reason'] == 'visible_missing_bar_gap' for x in output['orders'])
    assert output['fills']==[]


def test_future_price_changes_cannot_change_past_state():
    d = design('breakout_long')
    original = bars([100., 100., 103., 104., 105., 107., 100., 100.])
    alternate = deepcopy(original)
    for row in alternate[5:]:
        for key in ('open', 'high', 'low', 'close'):
            row[key] *= 2
    states = []
    for rows in [original, alternate]:
        state = new_state(d, 'breakout-fixed')
        for row in rows[:5]:
            reduce_bar(state, row)
        states.append(state)
    assert states[0] == states[1]


def test_stop_before_target_and_no_future_trailing_level():
    d = design('breakout_long')
    rows = bars([100., 100., 103., 103., 103., 103., 103.],
                lows=[99.9,99.9,102.9,102.9,90.,102.9,102.9],
                highs=[100.1,100.1,103.1,103.1,130.,103.1,103.1])
    output = replay(rows, d, 'breakout-fixed')
    assert any(x['reason'] == 'stop_loss' for x in output['fills'])
    assert not any(x['reason'] == 'target' for x in output['fills'])
    assert audit_ledger(output, d, 'breakout-fixed')['verified']


def test_short_collateral_funding_and_gap_deficit_are_explicit():
    d = design('breakdown_short')
    d['accounts'][0]['funding_bps_per_bar'] = 1
    rows = bars([100., 100., 95., 94., 93., 400., 400., 400.])
    output = replay(rows, d, 'breakout-fixed')
    assert any(x['direction'] == -1 for x in output['fills'])
    assert output['summary']['funding_paid'] > 0
    assert output['summary']['insolvency_deficit'] > 0
    assert output['summary']['final_equity'] >= 0 and output['state']['cash'] >= 0
    assert audit_ledger(output, d, 'breakout-fixed')['verified']


def test_partial_target_completes_frozen_fraction_over_later_volume():
    d = design('breakout_long', 'partial_trailing')
    d['accounts'][0]['parameters'].update(take_profit_bps=100, trail_bps=1000)
    rows = bars([100.,100.,103.,103.,103.,106.,106.,106.],
                volumes=[10000.,10000.,10000.,10000.,10000.,10.,10000.,10000.])
    out = replay(rows, d, 'breakout-fixed')
    entry_qty = sum(f['qty'] for f in out['fills'] if f['action']=='entry')
    target_fills = [f for f in out['fills'] if f['reason']=='partial_target']
    assert len(target_fills) == 2
    assert sum(f['qty'] for f in target_fills) == pytest.approx(entry_qty * .5)
    assert audit_ledger(out, d, 'breakout-fixed')['verified']


def test_triggered_stop_residual_does_not_disappear_after_price_recovers():
    d = design('breakout_long')
    rows = bars([100.,100.,103.,103.,103.,103.,103.,103.],
                volumes=[10000.,10000.,10000.,10000.,10000.,10.,10000.,10000.],
                lows=[99.9,99.9,102.9,102.9,102.9,90.,102.9,102.9])
    out = replay(rows, d, 'breakout-fixed')
    assert any(f['reason']=='stop_loss_residual' for f in out['fills'])
    assert audit_ledger(out, d, 'breakout-fixed')['verified']


def test_unavailable_high_cannot_raise_trailing_stop_early():
    d = design('breakout_long', 'partial_trailing')
    d['accounts'][0]['parameters'].update(take_profit_bps=100, trail_bps=1000)
    rows = bars([100.,100.,103.,103.,103.,103.,103.,103.,103.],
                highs=[100.1,100.1,103.1,103.1,105.,200.,103.1,103.1,103.1])
    out = replay(rows, d, 'breakout-fixed')
    stop_fills = [f for f in out['fills'] if f['reason'].startswith('stop_loss')]
    assert stop_fills
    # The exceptional high at 00:05 closes at 00:06 and arrives at 00:07.
    assert all(timestamp(f['bar_open_time']) >= timestamp('2026-11-10T00:07:00Z') for f in stop_fills)


def test_zero_volume_marks_stay_stale_instead_of_becoming_cash():
    d = design('buy_hold')
    rows = bars([100.] * 8, volumes=[10000.,10000.,10000.,0.,0.,0.,0.,0.])
    out = replay(rows, d, 'breakout-fixed')
    assert out['summary']['open_positions'] == 1
    assert out['summary']['stale_observations'] > 0
    assert out['summary']['final_equity'] == pytest.approx(10000 - out['summary']['fees_paid'])


def test_absent_symbol_and_missing_tail_are_explicit_not_no_opportunity():
    d = design('cash')
    d['market']['symbols'].append('ETH'); d['market']['instrument']['ETH']='ETHUSDT'
    out = replay(bars([100.] * 8), d, 'breakout-fixed')
    assert out['summary']['coverage_status'] == 'partial_not_no_opportunity'
    assert out['summary']['missing_market_bars'] == {'BTC':52, 'ETH':60}


def test_intrabar_limit_entry_cannot_assume_same_bar_target_happened_later():
    d = design('breakout_long', 'fixed_target')
    d['accounts'][0]['parameters'].update(entry_order_type='limit', entry_limit_offset_bps=1000)
    rows = bars([100.,100.,103.,103.,103.,100.,100.],
                lows=[99.9,99.9,102.9,102.9,92.,99.9,99.9],
                highs=[100.1,100.1,103.1,103.1,120.,100.1,100.1])
    out = replay(rows, d, 'breakout-fixed')
    assert any(f['action']=='entry' and f['bar_open_time']=='2026-11-10T00:04:00Z' for f in out['fills'])
    assert not any(f['reason']=='target' and f['bar_open_time']=='2026-11-10T00:04:00Z' for f in out['fills'])
    assert audit_ledger(out, d, 'breakout-fixed')['verified']


def _two_asset_design(family='buy_hold', latency=60):
    d = design(family)
    d['market'].update(symbols=['BTC','ETH'], instrument={'BTC':'BTCUSDT','ETH':'ETHUSDT'})
    d['risk'].update(initial_cash=1000, allocation_fraction=.5, max_positions=2)
    d['data_policy'].update(publication_latency_seconds=latency, max_staleness_seconds=max(latency,180))
    d['accounts'][0]['fee_bps']=0
    return d


def _with_latency(rows, latency):
    for row in rows:
        row['available_at']=iso(timestamp(row['close_time'])+latency)
    return rows


def _entry_intent(output, symbol):
    return next(x for x in output['orders'] if x['symbol']==symbol and x['action']=='entry' and x['status']=='created')


def test_unpublished_open_cannot_change_other_asset_order_full_identity():
    d=_two_asset_design(latency=180); d['risk']['allocation_fraction']=.25
    original=_with_latency(bars([100.]*11)+bars([100.]*11,symbol='ETH',volumes=[0.]*4+[10000.]*7),180)
    changed=deepcopy(original); changed[7].update(open=200.,high=200.1)
    left,right=[replay(r,d,'breakout-fixed') for r in (original,changed)]
    assert _entry_intent(left,'ETH')==_entry_intent(right,'ETH')
    assert _entry_intent(left,'ETH')['qty']==pytest.approx(2.5)


def test_unobserved_stop_cash_cannot_change_other_asset_order_default_latency():
    d=_two_asset_design('breakout_long')
    original=bars([100.,100.,103.,103.,103.,103.,103.,103.])+bars([100.,100.,100.,100.,110.,110.,110.,110.],symbol='ETH')
    changed=deepcopy(original); changed[5]['low']=90.
    left,right=[replay(r,d,'breakout-fixed') for r in (original,changed)]
    assert _entry_intent(left,'ETH')==_entry_intent(right,'ETH')
    assert any(f['reason']=='stop_loss' for f in right['fills'])
    for out in (left,right): assert audit_ledger(out,d,'breakout-fixed')['verified']


def test_unknown_limit_fill_or_no_fill_keeps_same_known_reservation():
    d=_two_asset_design(latency=180); d['risk']['allocation_fraction']=.4
    d['accounts'][0]['parameters'].update(entry_order_type='limit',entry_limit_offset_bps=1000)
    original=_with_latency(bars([100.]*10)+bars([100.]*10,symbol='ETH',volumes=[0.,0.]+[10000.]*8),180)
    changed=deepcopy(original); changed[4]['low']=89.9
    left,right=[replay(r,d,'breakout-fixed') for r in (original,changed)]
    assert _entry_intent(left,'ETH')==_entry_intent(right,'ETH')
    assert not any(f['symbol']=='BTC' and f['action']=='entry' for f in left['fills'])
    assert any(f['symbol']=='BTC' and f['action']=='entry' for f in right['fills'])


def test_unobserved_funding_cannot_resize_other_asset_order():
    d=_two_asset_design('breakdown_short'); d['accounts'][0]['funding_bps_per_bar']=100
    original=bars([100.,100.,95.,95.,95.,90.,90.,90.])+bars([100.,100.,100.,100.,90.,90.,90.,90.],symbol='ETH')
    changed=deepcopy(original); changed[5].update(open=94.,high=94.1)
    left,right=[replay(r,d,'breakout-fixed') for r in (original,changed)]
    assert _entry_intent(left,'ETH')==_entry_intent(right,'ETH')
    assert left['summary']['funding_paid']!=right['summary']['funding_paid']
    for out in (left,right): assert audit_ledger(out,d,'breakout-fixed')['verified']


@pytest.mark.parametrize('family,prices,lows,highs',[
    ('breakout_long',[100.,110.,110.,110.,110.],[100.,110.,90.,110.,110.],[100.,110.,110.,110.,110.]),
    ('breakdown_short',[100.,90.,90.,90.,90.],[100.,90.,90.,90.,90.],[100.,90.,110.,90.,90.])])
def test_capacity_exhausted_by_entry_still_latches_stop_and_blocks_addition(family,prices,lows,highs):
    d=design(family); d['risk'].update(initial_cash=1000,max_participation=1)
    d['accounts'][0]['parameters'].update(lookback_bars=1,cooldown_bars=100)
    d['accounts'][0]['fee_bps']=0
    d['data_policy']['publication_latency_seconds']=0
    rows=_with_latency(bars(prices,lows=lows,highs=highs,volumes=[10000.,10000.,1.,10000.,10000.]),0)
    out=replay(rows,d,'breakout-fixed')
    assert sum(f['qty'] for f in out['fills'] if f['action']=='entry')==pytest.approx(1.)
    assert any(f['reason']=='stop_loss_residual' for f in out['fills'])
    assert not out['state']['positions']
    assert audit_ledger(out,d,'breakout-fixed')['verified']


@pytest.mark.parametrize('family,prices,lows,highs,expected',[
    ('breakout_long',[100.,110.,110.,120.],[100.,110.,110.,90.],[100.,110.,110.,120.],120.),
    ('breakdown_short',[100.,90.,90.,80.],[100.,90.,90.,80.],[100.,90.,90.,110.],80.)])
def test_due_time_exit_at_open_precedes_later_bar_stop(family,prices,lows,highs,expected):
    d=design(family,'time_exit'); d['risk'].update(initial_cash=1000,max_participation=1)
    d['accounts'][0]['parameters'].update(lookback_bars=1,max_holding_bars=1,cooldown_bars=100)
    d['accounts'][0]['fee_bps']=0; d['data_policy']['publication_latency_seconds']=0
    out=replay(_with_latency(bars(prices,lows=lows,highs=highs),0),d,'breakout-fixed')
    exits=[f for f in out['fills'] if f['action']=='exit']
    assert len(exits)==1 and exits[0]['reason']=='time_exit' and exits[0]['price']==expected
    assert audit_ledger(out,d,'breakout-fixed')['verified']


def test_exact_target_touch_after_equal_price_partial_entries():
    d=design('breakout_long'); d['risk'].update(initial_cash=1000,max_participation=1)
    d['accounts'][0]['parameters'].update(lookback_bars=1,take_profit_bps=1000,cooldown_bars=100)
    d['data_policy']['publication_latency_seconds']=0
    rows=_with_latency(bars([100.,110.,110.,110.,121.],
        lows=[100.,110.,110.,110.,121.],highs=[100.,110.,110.,110.,121.],
        volumes=[10000.,10000.,1.,10000.,10000.]),0)
    out=replay(rows,d,'breakout-fixed')
    assert len([f for f in out['fills'] if f['action']=='entry'])==2
    assert any(f['reason']=='target' and f['price']==121. for f in out['fills'])
    assert audit_ledger(out,d,'breakout-fixed')['verified']


@pytest.mark.parametrize('policy', ['fixed_target','partial_trailing','atr_trailing','time_exit'])
def test_all_exit_families_have_real_fills_and_auditable_accounts(policy):
    d = design('breakout_long', policy)
    d['accounts'][0]['parameters'].update(max_holding_bars=3, take_profit_bps=100)
    output = replay(bars([100.,100.,103.,104.,105.,106.,107.,100.,99.,98.]), d, 'breakout-fixed')
    assert output['fills']
    assert audit_ledger(output, d, 'breakout-fixed')['verified']
