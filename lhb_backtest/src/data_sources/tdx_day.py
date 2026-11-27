"""TDX stock .day decoding and bounded, recorded HTTP ZIP member reads."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import re
import struct
import time
import zipfile

import pandas as pd
import requests

from src.technical.artifacts import digest,utc_now,write_json


def decode_stock_day(data: bytes, code: str) -> pd.DataFrame:
    """Decode shares, including only the explicitly tagged uint32 overflow form."""
    if not re.fullmatch(r'(?:(?:00|30)\d{4}\.SZ|(?:60|68)\d{4}\.SH)',code):
        raise ValueError('Explicit A-share stock code required')
    if len(data)%32:raise ValueError('Truncated day record')
    rows=[]
    for offset in range(0,len(data),32):
        ymd,op,hi,lo,cl,amount,raw_volume,reserved=struct.unpack_from('<IIIIIfII',data,offset)
        date=pd.Timestamp(str(ymd)).strftime('%Y-%m-%d')
        if not 1990<=ymd//10000<=2100:raise ValueError('Invalid day date')
        volume=raw_volume
        if reserved & 0xffffff00 == 0xc3640000:
            remainder=reserved & 0xff
            if remainder>=100:raise ValueError('Invalid overflow remainder')
            volume=raw_volume*100+remainder
            if volume<=0xffffffff:raise ValueError('Unexpected non-overflow tagged volume')
        if not math.isfinite(amount) or amount<0 or hi<max(op,lo,cl) or lo>min(op,hi,cl):
            raise ValueError('Invalid stock day OHLCVA')
        rows.append(dict(stock_code=code,trade_date=date,open=op/100,high=hi/100,low=lo/100,close=cl/100,
                         volume=volume,amount=amount,raw_volume=raw_volume,reserved=reserved,
                         overflow=bool(reserved & 0xffffff00 == 0xc3640000)))
    frame=pd.DataFrame(rows)
    if len(frame) and (frame.duplicated(['stock_code','trade_date']).any() or not frame.trade_date.is_monotonic_increasing):
        raise ValueError('Duplicate/unsorted day dates')
    return frame


class ReferenceLedger:
    """Count before sending, preserve failures, and cache only content-checked receipts."""
    def __init__(self,folder):
        self.folder=Path(folder);self.plan=json.loads((self.folder/'plan.json').read_text(encoding='utf-8'))
        self.path=self.folder/'network.json';self.state=json.loads(self.path.read_text(encoding='utf-8'))
        if digest(self.folder/'plan.json')!=self.state['plan_sha256']:raise ValueError('Plan changed')
        if any(c['status']=='started' for c in self.state['calls']):raise ValueError('Unknown previous request; inspect its process')
        for call in self.state['calls']:
            if call.get('body_sha256') and digest(self.folder/call['body'])!=call['body_sha256']:
                raise ValueError('Saved response changed')

    def save(self):write_json(self.path,self.state)

    def begin(self,key,**details):
        frozen=self.folder/'reference_implementation.py'
        if frozen.exists() and digest(frozen)!=digest(Path(__file__)):raise ValueError('Reference implementation changed')
        if not frozen.exists():frozen.write_bytes(Path(__file__).read_bytes())
        previous=[c for c in self.state['calls'] if c['key']==key]
        if previous:raise ValueError('Request already attempted: '+key)
        if self.state['started_at'] is None:self.state['started_at']=utc_now()
        from datetime import datetime
        elapsed=time.time()-datetime.fromisoformat(self.state['started_at']).timestamp()
        if len(self.state['calls'])>=self.plan['max_calls'] or elapsed>=self.plan['max_network_seconds'] or self.state['bytes']>=self.plan['max_network_bytes']:
            raise RuntimeError('Finite network budget reached')
        call=dict(key=key,status='started',at=utc_now(),implementation_sha256=digest(Path(__file__)),**details)
        self.state['calls'].append(call);self.state['status']='running';self.save();return call

    def finish(self,call,data=b'',**details):
        destination=Path('responses')/f'{self.state["calls"].index(call):04d}.bin'
        path=self.folder/destination;path.parent.mkdir(exist_ok=True);path.write_bytes(data)
        self.state['bytes']+=len(data)
        call.update(body=str(destination),body_sha256=digest(path),bytes=len(data),finished_at=utc_now(),**details)
        self.save()

    def http_range(self,url,start,end,identity=None):
        key=f'HTTP {url} {start}-{end}'
        old=next((c for c in self.state['calls'] if c['key']==key),None)
        if old:
            if old['status']!='complete':raise RuntimeError('Prior range request failed')
            return (self.folder/old['body']).read_bytes(),old
        call=self.begin(key,url=url,start=start,end=end)
        data=bytearray();headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity','User-Agent':'A-share-research/1.0'}
        if identity:
            if identity.get('etag'):headers['If-Match']=identity['etag']
            elif identity.get('last_modified'):headers['If-Unmodified-Since']=identity['last_modified']
        session=requests.Session();session.trust_env=False
        try:
            with session.get(url,headers=headers,stream=True,timeout=(5,25)) as response:
                call['response_headers']=dict(response.headers)
                call.update(etag=response.headers.get('ETag'),last_modified=response.headers.get('Last-Modified'))
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if response.status_code!=206 or not match or tuple(map(int,match.groups()[:2]))!=(start,end):
                    raise RuntimeError('Endpoint did not honor the requested byte range')
                if identity and any(identity.get(k) and response.headers.get(h)!=identity[k] for k,h in [('etag','ETag'),('last_modified','Last-Modified')]):
                    raise ValueError('Archive changed during range reads')
                for block in response.iter_content(65536):
                    data.extend(block)
                    if len(data)>end-start+1 or self.state['bytes']+len(data)>self.plan['max_network_bytes']:
                        raise RuntimeError('Response byte budget reached')
                if len(data)!=end-start+1:raise ValueError('Truncated range response')
            self.finish(call,bytes(data),status='complete',total=int(match[3]))
        except Exception as exc:
            self.finish(call,bytes(data),status='failed',error=repr(exc));raise
        finally:session.close()
        return bytes(data),call


class HTTPRangeReader(io.RawIOBase):
    def __init__(self,ledger,url):
        self.ledger=ledger;self.url=url;_,head=ledger.http_range(url,0,0)
        self.size=head['total'];self.position=0
        self.identity={'etag':head.get('etag'),'last_modified':head.get('last_modified')}
        if not any(self.identity.values()):raise ValueError('Archive has no stable identity')
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=self.position<=self.size:raise ValueError('Range seek outside archive')
        return self.position
    def read(self,size=-1):
        size=self.size-self.position if size<0 else min(size,self.size-self.position)
        if size==0:return b''
        if size>16*1024**2:raise ValueError('Unbounded ZIP read rejected')
        data,_=self.ledger.http_range(self.url,self.position,self.position+size-1,self.identity)
        self.position+=len(data);return data


def fetch_official_days(ledger,codes,url='https://data.tdx.com.cn/vipdoc/hsjday.zip'):
    out=ledger.folder/'official_day';out.mkdir(exist_ok=True)
    with zipfile.ZipFile(HTTPRangeReader(ledger,url)) as archive:
        for code in codes:
            name=('sz' if code.endswith('.SZ') else 'sh')+code[:6]+'.day'
            matches=[v for v in archive.infolist() if v.filename.replace('\\','/').split('/')[-1].lower()==name]
            if len(matches)!=1 or matches[0].file_size>4*1024**2:raise ValueError('Missing/oversized official stock member')
            data=archive.read(matches[0]);(out/(code+'.day')).write_bytes(data)
            decode_stock_day(data,code).to_parquet(out/(code+'.parquet'),index=False)
    return out
