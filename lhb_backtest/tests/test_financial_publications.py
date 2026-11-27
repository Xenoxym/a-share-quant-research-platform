import json
from datetime import datetime
from zoneinfo import ZoneInfo

from src.ingestion.financial_publications import normalize_announcement,collect


def row(title='2025年年度报告',ident='1'):
    return {'announcementTitle':title,'announcementId':ident,'secCode':'600519',
            'announcementTime':int(datetime(2026,4,17,tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()*1000),
            'adjunctUrl':'finalpage/2026-04-17/1.PDF'}


def test_date_only_and_summary_do_not_certify_values():
    r=normalize_announcement(row())
    assert r['period_end']=='2025-12-31' and r['time_precision']=='date_only'
    assert r['available_after_date_only']=='2026-04-18T00:00:00+08:00'
    assert not r['historical_pit_certified'] and r['value_version_binding']=='not_verified'
    assert normalize_announcement(row('2025年年度报告摘要'))['kind']=='summary'
    assert normalize_announcement(row('2025年第一季度报告'))['period_end']=='2025-03-31'
    assert normalize_announcement(row('2025年年度报告（修订版）'))['revision_title']


class Response:
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def raise_for_status(self):pass
    def iter_content(self,size):yield json.dumps(self.data).encode()


def test_repeating_page_is_bounded_and_old_index_stays(tmp_path,monkeypatch):
    import src.ingestion.financial_publications as m
    (tmp_path/'publication_orgs.json').write_text(json.dumps({'SH600519':'org'}))
    pointer=tmp_path/'publication_index.json';pointer.write_text('old publication')
    def post(*args,**kwargs):
        assert kwargs['data']['pageSize']=='30'
        return Response({'announcements':[row()],'hasMore':True})
    monkeypatch.setattr(m.requests,'post',post)
    path,result=collect(tmp_path,['SH600519'],max_requests=10)
    assert result['status']=='partial' and len(result['requests'])==2
    assert 'repeated' in result['errors'][0]['error']
    assert pointer.read_text()=='old publication'


def test_complete_pages_and_resume_do_not_reset_attempts(tmp_path,monkeypatch):
    import src.ingestion.financial_publications as m
    (tmp_path/'publication_orgs.json').write_text(json.dumps({'SH600519':'org'}))
    monkeypatch.setattr(m.requests,'post',lambda *a,**k:Response({'announcements':[row()],'hasMore':True}))
    receipt,result=collect(tmp_path,['SH600519'],max_requests=2)
    def good(*args,**kwargs):
        second=kwargs['data']['pageNum']=='2'
        return Response({'announcements':[row(ident='2' if second else '1')],'hasMore':not second})
    monkeypatch.setattr(m.requests,'post',good)
    _,resumed=collect(tmp_path,['SH600519'],max_requests=4,resume_receipt=receipt)
    assert resumed['status']=='completed' and len(resumed['requests'])==4 and resumed['documents']==2
    assert json.loads((tmp_path/'publication_index.json').read_text())['sha256']==resumed['sha256']


def test_missing_page_flag_and_disappearing_history_cannot_publish(tmp_path,monkeypatch):
    import src.ingestion.financial_publications as m
    (tmp_path/'publication_orgs.json').write_text(json.dumps({'SH600519':'org'}))
    monkeypatch.setattr(m.requests,'post',lambda *a,**k:Response({'announcements':[row(),row(ident='2')],'hasMore':False}))
    _,first=collect(tmp_path,['SH600519'])
    original=(tmp_path/'publication_index.json').read_bytes()
    monkeypatch.setattr(m.requests,'post',lambda *a,**k:Response({'announcements':[row()],'hasMore':False}))
    _,smaller=collect(tmp_path,['SH600519'])
    assert smaller['status']=='partial' and (tmp_path/'publication_index.json').read_bytes()==original
    monkeypatch.setattr(m.requests,'post',lambda *a,**k:Response({'announcements':[row()]}))
    _,missing=collect(tmp_path,['SH600519'])
    assert missing['status']=='partial' and (tmp_path/'publication_index.json').read_bytes()==original


def test_resume_cannot_expand_history_with_old_completed_codes(tmp_path,monkeypatch):
    import pytest
    import src.ingestion.financial_publications as m
    (tmp_path/'publication_orgs.json').write_text(json.dumps({'SH600519':'org'}))
    monkeypatch.setattr(m.requests,'post',lambda *a,**k:Response({'announcements':[row()],'hasMore':True}))
    path,_=collect(tmp_path,['SH600519'],start_year=2025,max_requests=1)
    with pytest.raises(ValueError,match='matching'):
        collect(tmp_path,['SH600519'],start_year=2022,max_requests=2,resume_receipt=path)


def test_correction_search_keeps_unmapped_financial_notices_and_empty_search(tmp_path,monkeypatch):
    import src.ingestion.financial_publications as m
    (tmp_path/'publication_orgs.json').write_text(json.dumps({'SH600519':'org'}))
    terms=[]
    def post(*args,**kwargs):
        term=kwargs['data']['searchkey'];terms.append(term)
        docs=[row()] if not term else [row('关于前期会计差错更正的公告','2')] if term=='更正' else []
        return Response({'announcements':docs or None,'hasMore':False,'totalAnnouncement':len(docs)})
    monkeypatch.setattr(m.requests,'post',post)
    _,r=collect(tmp_path,['SH600519'],include_corrections=True)
    assert r['status']=='completed' and terms==['','更正','修订']
    docs=json.loads(__import__('pathlib').Path(r['snapshot']).read_text(encoding='utf-8'))['records']
    assert next(x for x in docs if x['announcement_id']=='2')['period_end'] is None
    assert normalize_announcement(row('关于股东质押的更正公告')) is None
    assert normalize_announcement(row('关于向参股公司提供财务资助的更正公告')) is None
    assert normalize_announcement(row('《年报信息披露重大差错责任追究制度》（2022年4月修订）')) is None
