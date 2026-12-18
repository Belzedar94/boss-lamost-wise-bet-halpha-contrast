"""Replay a signed H-alpha contrast with local spectra and the published WISE curves."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
 os.environ[k]='1'
from pathlib import Path
import math, io, json, zipfile, hashlib
import numpy as np,pandas as pd
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
I=P/'input';O=P/'replay';base=I
O.mkdir(exist_ok=True)
def source(p):
 return pd.read_csv(p,dtype={k:str for k in ['source_id','dr4','name','sdss_id','gp_id','gaia_dr3_source_id','mobsid','obsid','TIC']})
def names():
 b=source(I/'bet.csv')
 assert len(b)==b.name.nunique()==3300
 assert ('Gaia DR3 '+b.name==b.DR3Name).all()
 return b.rename(columns={'name':'source_id'})
def sample(key):
 if key=='boss':return source(I/'oboss.csv')
 files=sorted((I/'lamost').glob(key+'*.csv'),key=lambda p:int(p.stem.split('_')[1]))
 assert len(files)==12
 pieces=[source(x) for x in files]
 d=pd.concat([x for x in pieces if len(x)],ignore_index=True).rename(columns={'gp_id':'source_id'})
 assert d.source_id.isin(names().source_id).all()
 return d
def spec(r):
 if r.survey=='boss':
  assert r.spec_file==Path(r.spec_file).name
  assert r.spec_file.startswith('spec-'+str(int(r.fieldid)).zfill(6)+'-'+str(int(r.mjd))+'-')
  name=r.spec_file
 elif r.survey in ['mrs','lrs']:
  assert str(r.obsid).isdigit()
  name=r.survey+str(r.obsid)+'.fits.gz'
 else:raise ValueError(r.survey)
 return I/'spec'/name
def verify():
 hh=json.loads((I/'hashes.json').read_bytes())
 assert set(hh)=={t.relative_to(I).as_posix()for t in I.rglob('*')if t.is_file()and t.name!='hashes.json'}
 for f,sha in hh.items():assert hashlib.sha256((I/f).read_bytes()).hexdigest()==sha,f
 return len(hh)
def assoc():
 stars=names().set_index('source_id')
 fields=pd.concat([source(I/f'cones{j}.csv')for j in range(0,88,16)])
 rows=[]
 for sid in primary_ids:
  r=stars.loc[sid]
  dx=3600*np.hypot((fields.ra-r.ra)*np.cos(np.deg2rad(r.dec)),fields.dec-r.dec)
  for i in np.flatnonzero(dx<5):
   z=fields.iloc[i]
   rows.append([sid,z.source_id,dx.iloc[i],z.g,z.c,z.ruwe,z.mp,z.blended,z['var'],r.Gmag,z.g-r.Gmag])
 t=pd.DataFrame(rows,columns='source_id dr4 sep g c ruwe mp blended var G3 delta'.split()).sort_values(['source_id','sep'])
 u=t.drop_duplicates('source_id')
 assert len(u)==88 and u.dr4.nunique()==88 and u.sep.max()<.5
 t.to_csv(O/'gaia_fields.csv',index=False)
 return t
def same(x):
 x=valid(x,.08)
 x=x[~x.source_id.isin(excluded)]
 sel=[]
 for sid,d in x.groupby('source_id'):
  a=d[d.stage=='building'];b=d[d.stage=='fading']
  if a.empty or b.empty: continue
  val=abs(a.E.values[:,None]-b.E.values[None,:])
  i,j=np.unravel_index(val.argmin(),val.shape)
  sel.extend([a.iloc[i],b.iloc[j]])
 z=pd.DataFrame(sel).reset_index(drop=True)
 z['pair']=np.arange(len(z))//2
 z['match_diff']=np.repeat(abs(z.E.values[1::2]-z.E.values[::2]),2)
 return z
def imaging(r,f,star):
 with fits.open(f,memmap=False) as h:
  if r.survey=='boss':
   z=h[2].data[0]
   ra,dec=z['FIBER_RA'],z['FIBER_DEC']
   offset=int(z['FIBER_OFFSET'])
   assert str(z['CATALOGID'])==r.spec_file.split('-')[-1].split('.')[0]
   assert 3600*np.hypot((r.ra-star.ra)*np.cos(np.deg2rad(star.dec)),r.dec-star.dec)<1.5
  else:
   z=h[0].header
   ra,dec=z['RA'],z['DEC'];offset=0
   assert int(z['FIBERID'])==int(r.fiberid)
  sep=3600*np.hypot((ra-star.ra)*np.cos(np.deg2rad(star.dec)),dec-star.dec)
  assert sep<(3.2 if offset else 1.5), (r.source_id,sep)
  return dict(fiber_offset=offset,sep_fiber_arcsec=sep)
def local(q):
 a=names().set_index('source_id')
 out=[];frames=[]
 for r in q.itertuples():
  f=spec(r);z=raw(r,f)
  v=measure(z);v.update(extra(r,z));v.update(imaging(r,f,a.loc[r.source_id]))
  v['file']=f.name
  out.append(v);frames.append(z)
 return pd.concat([q.reset_index(drop=True),pd.DataFrame(out)],axis=1),frames
def signed(q,frames):
 # The pre-specified sign null is computed on pair differences. Reassign actual spectra
 # with the first sign vector, inject on those new labels and rerun the same measurement.
 z=q[q.EW.notna()].groupby('pair').filter(lambda a:len(a)==2)
 a=z[z.stage=='fading'].sort_values('pair')
 b=z[z.stage=='building'].sort_values('pair')
 assert np.array_equal(a.pair,b.pair)
 diff=a.EW.values-b.EW.values
 signs=np.random.default_rng(864912).choice([-1.,1.],size=(9999,len(diff)))
 null=(signs@diff)/len(diff)
 t=[]
 for ia,ib,s in zip(a.index,b.index,signs[0]):
  plus,minus=(ia,ib)if s==1 else (ib,ia)
  u=frames[plus];x,f,w,m=u
  # The continuum is measured before the injection. Inject into the original flux pixels.
  t.append([int(q.loc[ia,'pair']),s,q.loc[plus,'source_id'],measure(u)['EW']-measure(frames[minus])['EW'],measure(u,5.)['EW']-measure(frames[minus])['EW']])
 rows=pd.DataFrame(t,columns=['pair','sign','injected_source','background','after'])
 rows.to_csv(O/'signed_injection.csv',index=False)
 assert np.allclose(rows.background,signs[0]*diff)
 hit=int((null>=np.mean(diff)).sum())
 return dict(observed=float(np.mean(diff)),permutations=len(null),hits=hit,p_plus_one=(1+hit)/(1+len(null)),null_sd=float(np.std(null,ddof=1)),first_null=float(rows.background.mean()),injected=5.,after=float(rows.after.mean()),recovered=float((rows.after-rows.background).mean())),null

@lru_cache(maxsize=1)
def storelc():
 return zipfile.ZipFile(base/'wiselc.zip')
@lru_cache(maxsize=3600)
def curve(s):
 z=pd.read_csv(io.BytesIO(storelc().read('wise_lc/'+s+'.csv'))).sort_values('mjd')
 z=z[np.isfinite(z.w1mpro_ep+z.w2mpro_ep)&(z.mjd>56500)]
 return z[['mjd','w1mpro_ep','w2mpro_ep']].to_numpy(dtype=float).T
def shape(s,t):
 u,g,h=curve(s)
 if len(u)<8 or not u[0]<t<u[-1]:return
 lo=np.searchsorted(u,t,side='right')-1;hi=lo+1
 if u[hi]-u[lo]>245 or u[hi]-u[lo]<90:return
 g0=np.median(np.sort(g)[-3:]);h0=np.median(np.sort(h)[-3:])
 wg=g0-g;wh=h0-h
 event=np.median(np.sort(wg)[-2:])
 E=np.interp(t,u,wg);E2=np.interp(t,u,wh)
 tlo,thi=u[lo],u[hi]
 change=wg[hi]-wg[lo];change2=wh[hi]-wh[lo]
 p=(t-tlo)/(thi-tlo)
 return [g0,h0,event,float(E),float(E2),change,change2,tlo,thi,p,lo,hi]
def frame(key):
 x=sample(key).copy()
 if key=='lrs':x['snr']=x.snrr
 x=x.sort_values('snr',ascending=False).drop_duplicates(['source_id','mjd'])
 a=x.merge(names()[['source_id','Gmag','BPmag','RPmag','w1_ptp','P']],on='source_id')
 rows=[]
 for r in a.itertuples():
  d=shape(r.source_id,r.mjd)
  if d:rows.append([r.Index,*d])
 v=pd.DataFrame(rows,columns='ix g0 h0 event E W2 d1 d2 t0 t1 phase lo hi'.split()).set_index('ix')
 b=a.join(v,how='inner')
 b['amp']=abs(b.d1);b['range']=b.E/b.event;b['red']=(b.g0-b.h0)
 b['color']=b.BPmag-b.RPmag;b['stage']=np.where(b.d1>0,'building','fading')
 b['survey']=key
 return b
def valid(u,delta=.10):
 ok=(u.event>=.25)&(u.amp>=delta)&(u.d1*u.d2>0)&(abs(u.d2)>.07)&(u.E>-.03)&u.P.isna()
 return u[ok]
def best(x):
 w=x.copy()
 w['priority']=w.amp.clip(upper=.65)*np.sqrt(w.snr.clip(upper=85))
 return w.sort_values(['priority','source_id'],ascending=[False,True]).drop_duplicates('source_id').copy()

def assign(x):
 x=best(valid(x,.08)).reset_index(drop=True)
 x=x[~x.source_id.isin(excluded)].copy()
 rows=[];costs=[]
 for key in ['boss','lrs','mrs']:
  a=x[(x.survey==key)&(x.stage=='building')];b=x[(x.survey==key)&(x.stage=='fading')]
  if len(a)==0 or len(b)==0:continue
  delta=lambda k:abs(a[k].to_numpy()[:,None]-b[k].to_numpy()[None,:])
  dE=delta('E');dA=delta('event')
  speed=abs(np.log(a.amp.to_numpy()[:,None]/b.amp.to_numpy()[None,:]))
  cost=(dE/.050)**2+(dA/.33)**2+(speed/.93)**2+(delta('color')/1.35)**2+(delta('phase')/.75)**2
  good=(dE<=.100)&(dA<=.52)&(speed<1.38)
  ix,iy=linear_sum_assignment(np.where(good,cost,1e5))
  for i,j in zip(ix,iy):
   if good[i,j]:
    rows.extend([a.iloc[i],b.iloc[j]]);costs.extend([cost[i,j]]*2)
 d=pd.DataFrame(rows).reset_index(drop=True)
 d['pair']=np.arange(len(d))//2;d['match_cost']=costs
 return d

c=299792.458
lam0=6564.61
def raw(r,path):
 with fits.open(path,memmap=False)as h:
  if r.survey=='boss':
   a=h[2].data[0]
   assert int(a['SDSS_ID'])==int(r.sdss_id) and int(a['MJD'])==int(r.mjd)
   z=h[1].data
   x=10**z['LOGLAM'].astype(float);m=z['AND_MASK']==0
  else:
   hh=h[0].header
   assert int(hh['OBSID'])==int(r.obsid) and int(hh['MJD'])==int(r.mjd) and hh['HELIO'] and hh['VACUUM']
   hd='COADD_R' if r.survey=='mrs'else 1
   if r.survey=='mrs' and h[hd].data is None:
    assert str(r.mobsid).startswith(str(r.obsid)) and str(r.mobsid).endswith('R')
    hd='R-'+str(r.mobsid)[len(str(r.obsid)):-1]
   z=h[hd].data[0]
   x=z['WAVELENGTH'].astype(float);m=z['PIXMASK' if str(hd).startswith('R-') else 'ANDMASK']==0
  f=z['FLUX'].astype(float);w=z['IVAR'].astype(float)
  m=m&np.isfinite(x+f+w)&(w>0)
 return x,f,w,m
def measure(a,amplitude=0,center=lam0,vmax=580):
 x,f,w,m=a
 u=c*(x/center-1)
 r=(abs(u)<2400)&(abs(u)>1300)&m
 if min(np.sum(r&(u<0)),np.sum(r&(u>0)))<5:return {}
 region=abs(u)<vmax
 if np.sum(m&region)<.90*np.sum(region):return {}
 for step in range(3):
  poly=np.polyfit(u[r],f[r],1)
  g=np.polyval(poly,u)
  noise=1.4826*np.median(abs(f[r]-g[r]))
  if not np.all(g[region]>0):return {}
  keep=r&(abs(f-g)<np.maximum(3.2*noise,.025*abs(g)))
  if min(np.sum(keep&(u<0)),np.sum(keep&(u>0)))<5:break
  r=keep
 idx=region&m
 width=np.gradient(x)
 template=np.exp(-.5*(u/180)**2)*region
 template=template/(template@width)
 if amplitude:
  f=f+g*amplitude*template
 excess=f[idx]/g[idx]-1
 v=u[idx];d=width[idx]
 err=1/np.sqrt(w[idx])/g[idx]
 core=abs(v)<190
 return dict(EW=d@excess,sig=np.hypot(np.linalg.norm(d*err),noise/np.median(g[idx])*d.sum()/np.sqrt(r.sum())),core=d[core]@excess[core],wing=d[~core]@excess[~core],n=len(v),vpk=v[np.argmax(excess)],peak=1+np.max(excess),cont_scatter=noise/np.median(g[idx]))
def paired(q):
 x=q[q.stage=='fading'].set_index('pair')
 y=q[q.stage=='building'].set_index('pair')
 z=x[['survey']].copy()
 for k in ['EW','core','wing','E','event','color','W2','amp','snr']:
  z['d'+k]=x[k]-y[k]
 z['bright']=x.EW;z['rise']=y.EW
 z['ok']=z.dEW.notna()
 return z

def regdiff(X,y):
 a=np.column_stack([np.ones(len(y))]+[np.asarray(v,float) for v in X])
 b=np.linalg.lstsq(a,y,rcond=None)[0];res=y-a@b;z=np.linalg.inv(a.T@a)
 h=(a@z*a).sum(axis=1)
 err=np.sqrt((z@(a.T*(res/(1-h))**2)@a@z).diagonal())
 return b,err
def detail(q,g,nss,ap):
 q=q.copy()
 g=g.sort_values(['source_id','sep'])
 nbrs=set(g[g.duplicated('source_id')&(g.delta<4)&(g.sep<5)].source_id)
 g=g.drop_duplicates('source_id')
 q=q.merge(g[['source_id','dr4','ruwe','mp','sep','blended']],on='source_id',validate='1:1',how='left')
 q=q.merge(ap[['source_id','teff_esphs','logg_esphs','vsini_esphs']],on='source_id',validate='1:1',how='left')
 q['nss']=q.dr4.isin(nss.source_id)
 q['nbr']=q.source_id.isin(nbrs)
 q['good']=~q.nss&~q.nbr&(q.ruwe<1.4)&(q.mp<=1)&(q.blended==0)
 q['near']=np.minimum(q.phase,1-q.phase)<.25
 q['ircolor']=q.red+q.W2-q.E
 return q
def tests(q):
 a=q[q.stage=='fading'].set_index('pair')
 b=q[q.stage=='building'].set_index('pair')
 d=paired(q)
 ks=['side','ircolor','teff_esphs','logg_esphs','vsini_esphs','diffuse','excold','shapeT','fast','q90','coreless','fluxE','midE','lateE']
 for k in ks:
  if k in a:d['d'+k]=a[k]-b[k]
 d['noNSS']=~(a.nss|b.nss)
 d['unblended']=~(a.nbr|b.nbr)
 d['isolated']=a.good&b.good
 d['near']=a.near&b.near
 d['narrow']=abs(d.dE)<=.05
 d['noNeb']=(a.diffuse<.5)&(b.diffuse<.5)
 d=d[d.ok]
 rows=[]
 def add(k,v):
  v=v.dropna()
  if len(v)>1:rows.append([k,len(v),v.mean(),v.sem(),v.median(),int((v>0).sum())])
 add('all',d.dEW)
 for name in ['noNSS','unblended','isolated','noNeb','near','narrow']:add(name,d[d[name]].dEW)
 for k in ['dside','dcore','dwing','dcoreless','dircolor','dE','dW2','dteff_esphs','dlogg_esphs']:
  if k in d:add(k,d[k])
 for vs in [['dE','devent','dcolor'],['dE','devent','dcolor','damp'],['dE','devent','dcolor','dW2'],['dircolor'],['dE','dircolor'],['dteff_esphs','dlogg_esphs','dE'],['dfluxE'],['dmidE'],['dlateE']]:
  if not set(vs)<=set(d):continue
  t=d.dropna(subset=vs)
  if len(t)<7:continue
  beta,sig=regdiff([t[k]for k in vs],t.dEW.values)
  rows.append(['adjust '+','.join(vs),len(t),beta[0],sig[0],np.nan,np.nan])
 return pd.DataFrame(rows,columns=['test','n','value','se','median','positive']),d
def extra(r,z):
 def er(lam,h):return measure(z,center=lam,vmax=h).get('EW',np.nan)
 e=er(6436.,580)
 diffuse=np.nanmax([0,er(6718.29,230),er(6585.27,230),er(6549.86,230)])
 q=measure(z);w=measure(z,vmax=110)
 # flux instead of mag interpolation and common accelerations in either direction
 f=r.phase;I=r.E-r.d1*f
 wave=2.5*np.log10(1-f+f*10**(.4*r.d1))+I
 return dict(side=e,diffuse=diffuse,coreless=q.get('EW',np.nan)-w.get('EW',np.nan),fluxE=wave,midE=I+r.d1*f**.5,lateE=I+r.d1*f**2)

def figures(q,d,t,s,null,frames):
 blue='#22699b';red='#b44520';green='#1c7964';ink='#1c2b40'
 colors={'boss':blue,'lrs':red,'mrs':green}
 labels={'boss':'BOSS','lrs':'LAMOST LRS','mrs':'LAMOST MRS'}
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':11,'axes.titlesize':12,'font.family':'DejaVu Sans','axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True})
 fig,axs=plt.subplots(2,2,figsize=(11.8,8.0),layout='constrained')
 fig.suptitle('Be transition stars  |  H-alpha at matched W1 brightening',fontsize=17,fontweight='bold',color=ink)
 a,b,h,p=axs.ravel()
 for k,r in d.groupby('survey'):
  name=labels[k]+'  ('+str(len(r))+')'
  a.scatter(r.rise,r.bright,s=35,c=colors[k],ec='white',lw=.5,label=name,zorder=3)
  b.scatter(r.dE,r.dEW,s=35,c=colors[k],ec='white',lw=.5,zorder=3)
 mx=max(d.rise.max(),d.bright.max())+1.6;mn=min(d.rise.min(),d.bright.min())-1.6
 a.plot([mn,mx],[mn,mx],c='grey',ls='--',lw=1)
 a.set(xlim=(mn,mx),ylim=(mn,mx),xlabel='Building  |  net H-alpha (Å)',ylabel='Fading  |  net H-alpha (Å)',title='A    Emission is stronger above the diagonal')
 a.legend(loc='lower right',fontsize=9,frameon=False)
 b.axhline(0,c='#627080',ls='--',lw=1)
 b.axvline(0,c='#627080',ls=':',lw=1)
 b.set(xlim=(-.107,.107),xlabel='Fading minus building W1 excess (mag)',ylabel='Difference in net H-alpha (Å)',title='B    The W1 match is within 0.10 mag')
 h.hist(null,bins=53,color='#80b7ce',edgecolor='white',linewidth=.25)
 h.axvline(d.dEW.mean(),lw=2,color=red,label='Measured mean')
 h.legend(frameon=False,fontsize=9,loc='upper left')
 h.set(xlabel='Mean pair difference (Å)',ylabel='Sign permutations',title='C    9,999 random swaps within pairs')
 for i,(tag,z)in enumerate([('All',d),('BOSS',d[d.survey=='boss']),('LAMOST LRS',d[d.survey=='lrs']),('LAMOST MRS',d[d.survey=='mrs']),('No NSS orbit',d[d.noNSS]),('Strict isolation',d[d.isolated]),('Near IR epoch',d[d.near])]):
  co=ink if i==0 else [ink,blue,red,green][i]if i<=3 else '#607589'
  p.errorbar(z.dEW.mean(),i,xerr=z.dEW.sem(),fmt='o',ms=6,color=co,capsize=4,lw=1.6)
 p.set_yticks(range(7),[f'{s}   {n}'for s,n in zip(['All','BOSS','LAMOST LRS','LAMOST MRS','No NSS orbit','Strict isolation','Near IR epoch'],[len(d)]+[int((d.survey==j).sum())for j in ('boss','lrs','mrs')]+[int(d[k].sum())for k in ('noNSS','isolated','near')])])
 p.set_ylim(6.6,-.6);p.axvline(0,c='grey',ls='--',lw=1)
 p.set(xlabel='Mean difference ± 1 standard error (Å)',title='D    Subsets and number of pairs')
 fig.savefig(O/'contrast.png',dpi=132,facecolor='white')
 plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(11.3,7.6),layout='constrained')
 fig.suptitle('Line profiles and limits of the phase comparison',fontsize=17,fontweight='bold',color=ink)
 a,b,h,p=axs.ravel()
 grid=np.arange(-920,921,10)
 curves={}
 for r in q[q.keep].itertuples():
  x,f,w,m=frames[r.Index]
  u=c*(x/lam0-1)
  valid=(abs(u)<2400)&(abs(u)>1300)&m
  for _ in range(3):
   g=np.polyval(np.polyfit(u[valid],f[valid],1),u)
   scatter=1.4826*np.median(abs(f[valid]-g[valid]))
   nxt=valid&(abs(f-g)<np.maximum(3.2*scatter,.025*abs(g)))
   if min(np.sum(nxt&(u<0)),np.sum(nxt&(u>0)))<5:break
   valid=nxt
  ix=m&(abs(u)<1200)
  curves[r.Index]=np.interp(grid,u[ix],f[ix]/g[ix])
 for phase,co in [('building',blue),('fading',red)]:
  wave=np.array([curves[i]for i in q.index[q.keep&(q.stage==phase)]])
  a.plot(grid,wave.mean(axis=0),c=co,lw=2,label=phase.capitalize())
 a.legend(frameon=False,fontsize=9)
 a.set(title='A    Mean profiles on the survey grid',xlabel='Velocity relative to 6564.61 Å (km/s)',ylabel='Continuum-normalized flux')
 a.axhline(1,lw=.8,c='grey')
 diff=np.array([curves[v.index[1]]-curves[v.index[0]]for _,v in q[q.keep].groupby('pair')])
 mid=diff.mean(axis=0);sd=diff.std(axis=0,ddof=1)/np.sqrt(len(diff))
 b.axvspan(-190,190,color='#eee6d4',alpha=.7)
 b.plot(grid,mid,color=green,lw=1.8)
 b.fill_between(grid,mid-sd,mid+sd,color=green,alpha=.18,lw=0)
 b.axhline(0,c='grey',lw=.9)
 b.set(title='B    Mean profile difference ± 1 standard error',xlabel='Velocity relative to 6564.61 Å (km/s)',ylabel='Fading minus building')
 for ax in [a,b]:
  for v in [-580,580]:ax.axvline(v,color='#63778c',ls='--',lw=.8)
  ax.set_xlim(-920,920)
 ts=t.set_index('test')
 for i,(key,txt) in enumerate([('all','Raw'),('adjust dE,devent,dcolor','W1, peak, BP-RP'),('adjust dE,dircolor','W1, W1-W2'),('adjust dE,devent,dcolor,dW2','Plus W2 excess'),('dcoreless','Outside 110 km/s'),('dside','Control at 6436 Å')]):
  row=ts.loc[key]
  h.errorbar(row.value,i,xerr=row.se,fmt='o',ms=5,capsize=3,color=[ink,green,green,red,blue,blue][i])
 h.set_yticks(range(6),['Raw','W1, peak, BP-RP','W1, W1-W2','W1, peak, BP-RP, W2','Outside 110 km/s','Control at 6436 Å'],fontsize=9)
 h.axvline(0,c='grey',ls='--',lw=.9);h.set_ylim(5.55,-.55)
 h.set(title='C    Conditional estimates',xlabel='Difference ± 1 standard error (Å)')
 for kk,(q1,lab,co)in enumerate([(s.dE.abs()<=.10,'Within 0.10 mag',blue),(s.dE.abs()>.10,'Wider W1 gap','#91979c')]):
  p.scatter(s.dE[q1],s.dEW[q1],color=co,ec='white',s=58,lw=.7,zorder=3,label=lab)
 p.axhline(0,c='grey',lw=1);p.axvspan(-.1,.1,color=blue,alpha=.06)
 p.set(title='D    Six repeat stars, mixed signs',xlabel='Same-star W1 difference (mag)',ylabel='H-alpha difference (Å)')
 p.legend(loc='upper left',frameon=False,fontsize=9)
 fig.savefig(O/'profiles.png',dpi=132,facecolor='white')
 plt.close(fig)

def main():
 global excluded,primary_ids
 ninput=verify()
 excluded=set(source(I/'excluded.csv').source_id)
 assert len(excluded)==25
 meta={key:sample(key)for key in ['boss','lrs','mrs']}
 v={k:frame(k)for k in meta}
 x=pd.concat(list(v.values()),ignore_index=True)
 q=assign(x)
 primary_ids=list(q.source_id)
 assert len(primary_ids)==len(set(primary_ids))==88
 assert not set(primary_ids)&excluded
 assert (q.groupby('pair').survey.nunique()==1).all()
 u=assoc()
 nss=pd.concat([source(I/'nss_two_body_orbit0.csv'),source(I/'new_nss_two_body_orbit0.csv')],ignore_index=True)
 aa,frames=local(q)
 rr=detail(aa,u,nss,source(I/'dr3.csv'))
 assert np.all(np.abs(rr.E.to_numpy()[::2]-rr.E.to_numpy()[1::2])<=.1000001)
 check,d=tests(rr)
 assert len(d)==43
 rr['keep']=rr.pair.isin(d.index)
 rr.to_csv(O/'all_spectra.csv',index=False)
 d.to_csv(O/'contrasts.csv')
 # Explicit grade boundary. How close is a direct repeat on the same star?
 same_stars=same(pd.concat([v[k]for k in ['lrs','mrs','boss']],ignore_index=True))
 b,_=local(same_stars)
 assert len(b)==12 and b.source_id.nunique()==6 and b.EW.notna().all()
 b.to_csv(O/'same_spectra.csv',index=False)
 sm=paired(b)
 sm['source_id']=b[b.stage=='building'].set_index('pair').source_id
 sm['other_survey']=b[b.stage=='building'].set_index('pair').survey
 sm.to_csv(O/'same_contrasts.csv')
 assert set(rr.file)|set(b.file)=={f.name for f in (I/'spec').glob('*')}
 controls,null=signed(rr,frames)
 def stats(x):
  t=x.dEW
  return dict(n=len(t),mean=float(t.mean()),se=float(t.sem()),median=float(t.median()),positive=int((t>0).sum()))
 bysurvey={k:stats(group) for k,group in d.groupby('survey')}
 clean=rr[rr.keep&(rr.fiber_offset==0)]
 nooffset=stats(d[d.index.isin(clean.groupby('pair').size().loc[lambda t:t==2].index)])
 check.to_csv(O/'sensitivity.csv',index=False)
 cases={}
 for k in meta:
  cases[k]=dict(index_rows=len(meta[k]),stars=int(meta[k].source_id.nunique()),bracket=len(v[k]),matched_pairs=int((q.survey==k).sum()//2))
 results=dict(index=cases,primary=stats(d),by_survey=bysurvey,no_fiber_offset=nooffset,controls=controls,matched=44,inputs=ninput,distinct_files=len(set(rr.file)|set(b.file)),repeat=stats(sm),repeat_close=stats(sm[sm.dE.abs()<=.10]),sensitivity=json.loads(check.to_json(orient='records',double_precision=12)),dropped_pairs=[int(i)for i in q.pair.unique()if i not in d.index],reidentified_DR4=int((rr.dr4!=rr.source_id).sum()),NSS=int(rr.nss.sum()),dr4_max_sep=float(rr.sep.max()))
 (O/'results.json').write_text(json.dumps(results,sort_keys=True,allow_nan=False,indent=2)+'\n','ascii')
 figures(rr,d,check,sm,null,frames)
 print('OK',ninput,'hashed inputs,',len(d),'matched pairs, mean %.5f +/- %.5f A'%(d.dEW.mean(),d.dEW.sem()),controls['hits'],'of',controls['permutations'],'sign nulls')
if __name__=='__main__':main()
