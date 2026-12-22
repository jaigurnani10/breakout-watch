import pandas as pd, numpy as np, os, sys
D=os.environ['BW_RAW']; OUT='Data_fresh'
os.makedirs(OUT,exist_ok=True)
for fn in os.listdir(D):
    if fn.endswith('.csv') and not os.path.exists(f'{OUT}/{fn}'): os.symlink(f'{D}/{fn}',f'{OUT}/{fn}')
f=pd.read_pickle('fresh/fresh.pkl').set_index('id')
# players with no 2026-27 row yet (debuted or returned after Nov 30): clone their latest row as a 2027 row
import shutil
for fn in ['Advanced.csv','Per 100 Poss.csv','Player Shooting.csv','Player Season Info.csv','Player Play By Play.csv']:
    df=pd.read_csv(f'{D}/{fn}'); have=set(df[df.season==2027].player_id); miss=[i for i in f.index if i not in have]
    if fn=='Advanced.csv': print('adding 2027 rows for',miss)
    last=df[df.player_id.isin(miss)].sort_values('season').groupby('player_id').tail(1).copy()
    last['season']=2027
    if 'experience' in last: last['experience']=last.experience+1
    if 'team' in last: last['team']=[f.loc[i,'team'] for i in last.player_id]
    p=f'{OUT}/{fn}'
    if os.path.islink(p): os.remove(p)
    pd.concat([df,last],ignore_index=True).to_csv(p,index=False)
D2=OUT
def target(df):
    r=df[(df.season==2027)&df.player_id.isin(f.index)]
    tot=r[r.team.str.match(r'\dTM')|~r.player_id.duplicated(keep=False)]
    return tot.index
def patch(fn,m):
    p=f'{OUT}/{fn}'
    if os.path.islink(p): os.remove(p)
    df=pd.read_csv(f'{D2}/{fn}'); idx=target(df); pid=df.loc[idx,'player_id']
    for c in ['age','team','pos','g','gs','mp']: df.loc[idx,c]=f.loc[pid,c].values
    for k,v in m.items():
        val=v(f.loc[pid]) if callable(v) else f.loc[pid,v].values
        df.loc[idx,k]=np.asarray(val,dtype=float) if k!='team' else val
    df.to_csv(p,index=False); print(fn,len(idx))
patch('Advanced.csv',dict(per='per',ts_percent='ts',x3p_ar='x3par',f_tr='ftr',orb_percent='orb',drb_percent='drb',
  trb_percent='trb',ast_percent='ast',stl_percent='stl',blk_percent='blk',tov_percent='tov',usg_percent='usg',
  ws_48='ws48',obpm='obpm',dbpm='dbpm',bpm='bpm',
  ws=lambda x:(x.ws48*x.mp/48).values, vorp=lambda x:((x.bpm+2)*x.mp/3936).values))
# keep ows/dws split proportional
a=pd.read_csv(f'{OUT}/Advanced.csv'); s=(a.season==2027)&a.player_id.isin(f.index)
tot=(a.loc[s,'ows']+a.loc[s,'dws']).replace(0,np.nan); sh=(a.loc[s,'ows']/tot).fillna(.5).clip(0,1)
a.loc[s,'ows']=a.loc[s,'ws']*sh; a.loc[s,'dws']=a.loc[s,'ws']*(1-sh); a.to_csv(f'{OUT}/Advanced.csv',index=False)
patch('Per 100 Poss.csv',dict(x2p_per_100_poss='fg2',x3p_per_100_poss='fg3',x3pa_per_100_poss='fg3a',x3p_percent='fg3p',
  fg_per_100_poss=lambda x:(x.fg2+x.fg3).values,fta_per_100_poss='fta',ft_percent='ftp',trb_per_100_poss='trb100',
  ast_per_100_poss='ast100',stl_per_100_poss='stl100',blk_per_100_poss='blk100',pts_per_100_poss='pts100',o_rtg='ortg',d_rtg='drtg'))
patch('Player Shooting.csv',dict(avg_dist_fga='dist',percent_fga_from_x0_3_range='f0',percent_fga_from_x3_10_range='f3',
  percent_fga_from_x10_16_range='f10',percent_fga_from_x16_3p_range='f16',percent_fga_from_x3p_range='f3a',
  percent_fga_from_x2p_range=lambda x:(1-x.f3a).values,fg_percent_from_x0_3_range='fg0',fg_percent_from_x10_16_range='fg10',
  fg_percent_from_x16_3p_range='fg16',percent_assisted_x2p_fg='ast2',percent_assisted_x3p_fg='ast3',
  percent_dunks_of_fga='dunk',percent_corner_3s_of_3pa='c3'))
sh=pd.read_csv(f'{OUT}/Player Shooting.csv'); m=(sh.season==2027)&sh.player_id.isin(f.index); v=f.fg3_10.reindex(sh.loc[m,'player_id']).values
sh.loc[m,'fg_percent_from_x3_10_range']=pd.Series(v,index=sh.index[m]).fillna(sh.loc[m,'fg_percent_from_x3_10_range']); sh.to_csv(f'{OUT}/Player Shooting.csv',index=False)

# awards the raw dataset may not have yet (scraped by scrape.py): add any missing season
if os.path.exists('fresh/awards.csv'):
    aw=pd.read_csv('fresh/awards.csv')
    for kind,fn in (('All-NBA','End of Season Teams.csv'),('All-Star','All-Star Selections.csv')):
        p=f'{OUT}/{fn}'; e=pd.read_csv(os.path.realpath(p))
        if os.path.islink(p): os.remove(p)
        new=aw[aw.type==kind]
        if kind=='All-NBA': new=new[~new.season.isin(e[(e.lg=='NBA')&(e.type=='All-NBA')].season)]
        else: new=new[~new.season.isin(e[e.lg=='NBA'].season)]
        if len(new):
            rows=new.assign(lg='NBA')
            if kind=='All-Star': rows=rows[['player','player_id','season','lg']].assign(team=None,replaced=False)
            else: rows=rows[['season','lg','type','number_tm','player','player_id']]
            e=pd.concat([rows,e],ignore_index=True); print('added',kind,sorted(new.season.unique()))
        e.to_csv(p,index=False)
