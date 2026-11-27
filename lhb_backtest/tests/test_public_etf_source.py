"""Synthetic ETF source and trading-calendar checks."""
import json

import numpy as np
import pandas as pd
import pytest

from tools.markets.global_assets import fetch_public_etfs as fetch


def response_and_calendar():
    opened = pd.to_datetime(['2024-07-03 13:30Z', '2024-07-05 13:30Z'])
    calendar = pd.DataFrame({'date': ['2024-07-03', '2024-07-05'], 'session_open': opened,
                             'session_close': pd.to_datetime(['2024-07-03 17:00Z', '2024-07-05 20:00Z'])})
    response = {'chart': {'error': None, 'result': [{'meta': {'symbol': 'SPY', 'currency': 'USD', 'exchangeTimezoneName': 'America/New_York'},
        'timestamp': [int(t.timestamp()) for t in opened],
        'indicators': {'quote': [{'open': [100., 100.], 'high': [112., 112.], 'low': [98., 98.], 'close': [110., 110.], 'volume': [1000, 1000]}],
                       'adjclose': [{'adjclose': [55., 55.]}]}}]}}
    return response, calendar


def test_source_identity_adjustment_and_early_close_availability():
    response, calendar = response_and_calendar()
    panel, receipt = fetch.parse('SPY', json.dumps(response), calendar)
    np.testing.assert_allclose(panel.adjusted_open, [50., 50.])
    np.testing.assert_allclose(panel.adjusted_high, [56., 56.])
    np.testing.assert_allclose(panel.adjusted_low, [49., 49.])
    assert panel.signal_available_at.iloc[0] == pd.Timestamp('2024-07-03 17:05Z')
    assert receipt['missing_sessions'] == []
    response['chart']['result'][0]['meta']['symbol'] = 'WRONG'
    with pytest.raises(ValueError, match='Response symbol'):
        fetch.parse('SPY', json.dumps(response), calendar)
