import struct
import io
import zipfile
import pytest
from src.data_sources.tdx_day import decode_stock_day,HTTPRangeReader,ReferenceLedger
from src.technical.artifacts import write_json,digest


def record(volume,reserved=0x10000):
    return struct.pack('<IIIIIfII',20010102,1000,1200,900,1050,123456.,volume,reserved)


def test_overflow_is_decoded_only_by_exact_tag():
    a=decode_stock_day(record(45678901,0xc3640007),'000001.SZ').iloc[0]
    assert a.volume==4567890107 and a.raw_volume==45678901 and a.overflow
    for tag in [0,1000,65536,3139,0xc3650007]:
        assert decode_stock_day(record(45678901,tag),'000001.SZ').iloc[0].volume==45678901


@pytest.mark.parametrize('raw',[record(45678901,0xc3640064),record(100,0xc3640001),record(100)[:-1]])
def test_invalid_encoding_rejected(raw):
    with pytest.raises(ValueError):decode_stock_day(raw,'000001.SZ')


def test_duplicate_and_invalid_market_rejected():
    with pytest.raises(ValueError):decode_stock_day(record(100)*2,'000001.SZ')
    with pytest.raises(ValueError):decode_stock_day(record(100),'000001.SH')


def test_range_zip_reads_only_requested_members():
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('vipdoc/sz/lday/sz000001.day',record(45678901,0xc3640007))
        z.writestr('irrelevant.bin',b'x'*1000000)
    data=b.getvalue()
    class Fake:
        def __init__(self):self.calls=[]
        def http_range(self,url,start,end,identity=None):
            self.calls.append((start,end));return data[start:end+1],dict(total=len(data),etag='abc')
    ledger=Fake()
    with zipfile.ZipFile(HTTPRangeReader(ledger,'test')) as z:
        result=z.read('vipdoc/sz/lday/sz000001.day')
    assert decode_stock_day(result,'000001.SZ').iloc[0].volume==4567890107
    assert all(end-start+1<len(data) for start,end in ledger.calls)


def test_ledger_preserves_failures_and_rejects_unknown_requests(tmp_path):
    write_json(tmp_path/'plan.json',dict(max_calls=1,max_network_seconds=120,max_network_bytes=100))
    write_json(tmp_path/'network.json',dict(plan_sha256=digest(tmp_path/'plan.json'),calls=[],bytes=0,started_at=None))
    ledger=ReferenceLedger(tmp_path);call=ledger.begin('request')
    with pytest.raises(ValueError,match='Unknown'):ReferenceLedger(tmp_path)
    ledger.finish(call,b'bad',status='failed')
    ledger=ReferenceLedger(tmp_path)
    assert ledger.state['bytes']==3
    with pytest.raises(RuntimeError,match='budget'):ledger.begin('second')
    (tmp_path/call['body']).write_bytes(b'different')
    with pytest.raises(ValueError,match='changed'):ReferenceLedger(tmp_path)
