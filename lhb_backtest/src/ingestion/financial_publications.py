"""Bounded CNINFO report index; dates do not authenticate current API values."""
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import re

import requests

from src.ingestion.update_contract import write_report
from src.technical.artifacts import digest

BASE='https://www.cninfo.com.cn'
HEADERS={'User-Agent':'Mozilla/5.0','Referer':BASE+'/'}


def normalize_announcement(row):
    title=re.sub('<[^>]+>','',row.get('announcementTitle',''))
    year=re.search(r'((?:19|20)\d{2})\s*年',title)
    if any(x in title for x in ('英文','English','审计报告','审计意见','责任追究制度','信息披露管理制度','章程','工作细则','管理办法')):
        return None
    ending=next((v for k,v in [('一季度','03-31'),('第一季度','03-31'),('半年度','06-30'),('中期报告','06-30'),('三季度','09-30'),('第三季度','09-30'),('年度报告','12-31')] if k in title),None)
    unmapped=not year or not ending
    if unmapped and not (any(x in title for x in ('更正','修订','重述')) and any(x in title for x in ('财务报告','财务数据','财务报表','会计','差错','年报','季报'))):return None
    dt=datetime.fromtimestamp(int(row['announcementTime'])/1000,ZoneInfo('Asia/Shanghai'))
    kind='summary' if '摘要' in title else 'full_report'
    if any(x in title for x in ('提示','更正公告','修正公告','取消','补充公告','说明')):kind='notice'
    if unmapped:kind='unmapped_correction'
    return {'announcement_id':str(row['announcementId']),'stock_code':str(row['secCode']),
            'period_end':None if unmapped else year[1]+'-'+ending,'title':title,'kind':kind,
            'revision_title':unmapped or any(x in title for x in ('修订','修正','更正','更新')),
            'announced_date':dt.date().isoformat(),'metadata_epoch_ms':row['announcementTime'],
            'time_precision':'date_only' if dt.time().isoformat()=='00:00:00' else 'source_clock_unverified',
            'available_after_date_only':(dt.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)).isoformat(),
            'url':'https://static.cninfo.com.cn/'+row['adjunctUrl'],
            'value_version_binding':'not_verified','historical_pit_certified':False}


def collect(root,codes,start_year=2022,max_requests=40,resume_receipt=None,include_corrections=False):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    codes=list(dict.fromkeys(codes))
    if not 1<=len(codes)<=20 or any(not re.fullmatch('(SH|SZ|BJ)[0-9]{6}',c) for c in codes):
        raise ValueError('Invalid bounded company scope')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    receipt_path=root/'runs'/('publications_'+stamp+'.json')
    receipt={'status':'running','source':BASE,'codes':codes,'start_year':start_year,'max_requests':max_requests,
             'end_date':datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
             'requests':[],'errors':[],'documents':0,'historical_pit_certified':False,
             'include_corrections':include_corrections}
    org_path=root/'publication_orgs.json'
    orgs=json.loads(org_path.read_text('utf-8')) if org_path.exists() else {}
    responses=root/'responses';responses.mkdir(exist_ok=True)
    records={}
    completed_codes=set()
    if resume_receipt is not None:
        previous=json.loads(Path(resume_receipt).read_text('utf-8'))
        if previous['status']!='partial' or previous['codes']!=codes or previous.get('start_year')!=start_year or previous.get('include_corrections',False)!=include_corrections:
            raise ValueError('Only a matching terminal partial index can resume')
        if max_requests<len(previous['requests']):
            raise ValueError('Resume budget is below attempts already used')
        receipt['requests']=list(previous['requests'])
        receipt['resumed_from']=str(resume_receipt)
        if not previous.get('end_date'):raise ValueError('Original publication window is not recorded')
        receipt['end_date']=previous['end_date']
        saved=Path(previous['snapshot'])
        if digest(saved)!=previous['sha256']:raise ValueError('Partial index changed')
        records={r['announcement_id']:r for r in json.loads(saved.read_text('utf-8'))['records']}
        completed_codes=set(codes)-{e['code'] for e in previous['errors']}
        if any(e['code']=='index' for e in previous['errors']):completed_codes=set()
    def post(endpoint,data):
        if len(receipt['requests'])>=max_requests:raise RuntimeError('Publication request budget exhausted')
        request={'endpoint':endpoint,'params':data,'started_utc':datetime.now(timezone.utc).isoformat()}
        receipt['requests'].append(request);write_report(receipt_path,receipt)
        try:
            with requests.post(BASE+endpoint,data=data,headers=HEADERS,timeout=(10,25),stream=True) as response:
                response.raise_for_status();body=bytearray()
                for chunk in response.iter_content(65536):
                    body.extend(chunk)
                    if len(body)>5_000_000:raise ValueError('Publication response exceeds bound')
            sha=hashlib.sha256(body).hexdigest();path=responses/sha
            if not path.exists():path.write_bytes(body)
            elif digest(path)!=sha:raise ValueError('Existing publication response changed')
            request.update(status='received',sha256=sha,bytes=len(body))
            return json.loads(body),sha
        except Exception as exc:
            request.update(status='failed',error=str(exc));raise
        finally:write_report(receipt_path,receipt)
    for code in codes:
        if code in completed_codes:continue
        try:
            symbol=code[2:]
            if code not in orgs:
                items,_=post('/new/information/topSearch/query',{'keyWord':symbol,'maxNum':'10'})
                orgs[code]=next(x['orgId'] for x in items if x['code']==symbol)
                write_report(org_path,orgs)
            for search_term in (['','更正','修订'] if include_corrections else ['']):
                page=1;seen=set();expected_total=None
                while True:
                    params={'stock':symbol+','+orgs[code],'tabName':'fulltext','pageSize':'30','pageNum':str(page),
                        'column':'sse' if code.startswith('SH') else 'szse','searchkey':search_term,'secid':'','plate':'',
                        'category':'' if search_term else 'category_ndbg_szsh;category_bndbg_szsh;category_yjdbg_szsh;category_sjdbg_szsh',
                        'trade':'','seDate':f'{start_year}-01-01~'+receipt['end_date'],
                        'sortName':'time','sortType':'asc','isHLtitle':'false'}
                    data,sha=post('/new/hisAnnouncement/query',params)
                    announcements=data.get('announcements')
                    # CNINFO's explicit zero-result response uses null, not [].
                    if announcements is None and type(data.get('totalAnnouncement')) is int and data['totalAnnouncement']==0 and data.get('hasMore') is False:
                        announcements=[]
                    if not isinstance(announcements,list):raise ValueError('Missing announcement list')
                    if type(data.get('hasMore')) is not bool:
                        raise ValueError('Missing or malformed pagination completion flag')
                    total=data.get('totalAnnouncement')
                    if total is not None:
                        if type(total) is not int or total<0:raise ValueError('Malformed announcement total')
                        if expected_total is not None and expected_total!=total:raise ValueError('Announcement total changed during pagination')
                        expected_total=total
                    if not announcements and page==1 and not search_term:raise ValueError('No official reports returned')
                    ids={str(x['announcementId']) for x in announcements}
                    if page>1 and not ids-seen:raise ValueError('Source pagination repeated or empty; index is incomplete')
                    seen.update(ids)
                    for row in announcements:
                        if str(row.get('secCode'))!=symbol:raise ValueError('Announcement belongs to another company')
                        item=normalize_announcement(row)
                        if item and (item['period_end'] is None or item['period_end']>=f'{start_year}-01-01'):
                            item['response_sha256']=sha;records[item['announcement_id']]=item
                    if not data['hasMore']:
                        if expected_total is not None and len(seen)!=expected_total:
                            raise ValueError('Announcement total disagrees with complete pages')
                        break
                    page+=1
            completed_codes.add(code)
        except Exception as exc:
            receipt['errors'].append({'code':code,'error':str(exc)})
            write_report(receipt_path,receipt)
    old_pointer=root/'publication_index.json'
    if old_pointer.exists() and not receipt['errors']:
        previous_pointer=json.loads(old_pointer.read_text('utf-8'))
        previous_file=Path(previous_pointer['snapshot'])
        if digest(previous_file)!=previous_pointer['sha256']:raise ValueError('Published index changed')
        previous=json.loads(previous_file.read_text('utf-8'))
        previous_ids={r['announcement_id'] for r in previous['records']
                      if r['stock_code'] in {c[2:] for c in codes} and (r['period_end'] is None or r['period_end']>=f'{start_year}-01-01')}
        if previous_ids-set(records):
            receipt['errors'].append({'code':'index','error':f'{len(previous_ids-set(records))} previously indexed reports disappeared'})
    receipt.update(status='completed' if not receipt['errors'] else 'partial',documents=len(records),completed_codes=sorted(completed_codes))
    document={'schema':'financial-publication-index-v1','records':sorted(records.values(),key=lambda r:(r['stock_code'],r['period_end'] or '',r['announced_date'],r['announcement_id'])),
              'codes':codes,'start_year':start_year,
              'historical_pit_certified':False,'boundary':'Official report metadata only; no authentication of F10 numerical versions.'}
    payload=json.dumps(document,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    sha=hashlib.sha256(payload).hexdigest();snapshot=root/'publication_indexes'/(sha+'.json');snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():snapshot.write_bytes(payload)
    elif digest(snapshot)!=sha:raise ValueError('Existing publication index changed')
    receipt.update(snapshot=str(snapshot),sha256=sha,finished_utc=datetime.now(timezone.utc).isoformat())
    write_report(receipt_path,receipt)
    if receipt['status']=='completed':
        write_report(root/'publication_index.json',{'snapshot':str(snapshot),'sha256':sha,'receipt':str(receipt_path)})
    return receipt_path,receipt
