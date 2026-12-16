"""Explicit future-scenario interface; never fetches future operations implicitly."""
import argparse
import pandas as pd
from oracle import ROOT,OPS,WELLS,predict_scenario

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--well',choices=list(WELLS),required=True);ap.add_argument('--origin',required=True)
    ap.add_argument('--future-operations',required=True,help='CSV with target_date plus ON_STREAM_HRS and optionally all nine allowed operating channels')
    ap.add_argument('--workbook',default=str(ROOT/'data/Volve production data.xlsx'))
    ap.add_argument('--group',choices=['hours','operations'],default='operations');ap.add_argument('--output',required=True)
    args=ap.parse_args();origin=pd.Timestamp(args.origin)
    raw=pd.read_excel(args.workbook,sheet_name='Daily Production Data');raw.DATEPRD=pd.to_datetime(raw.DATEPRD)
    history=raw[raw.WELL_BORE_CODE.eq(WELLS[args.well])].set_index('DATEPRD').sort_index()
    scenario=pd.read_csv(args.future_operations,parse_dates=['target_date'])
    if 'well' in scenario:scenario=scenario[scenario.well.eq(args.well)]
    if 'origin' in scenario:scenario=scenario[pd.to_datetime(scenario.origin).eq(origin)]
    scenario=scenario.set_index('target_date').sort_index()
    p=predict_scenario(args.well,history,origin,scenario,args.group)
    result=pd.DataFrame(dict(well=args.well,origin=origin,target_date=pd.date_range(origin+pd.Timedelta(days=1),periods=30),
                             lead=range(1,31),predicted=p,scenario='conditional on supplied future operating inputs',group=args.group))
    result.to_csv(args.output,index=False);print(result.to_string(index=False))
