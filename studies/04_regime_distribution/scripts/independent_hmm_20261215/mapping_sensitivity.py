import os
"""Check finite-draw region mapping against Gaussian half-space integration.
Three nearest-center regions need only a bivariate normal CDF per component.
This is secondary evaluation; it never affects independent HMM training.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/independent_hmm_20261215'
FS=['hicp','deposit_rate','unemployment','food_hicp','energy_index','nominal_gdp','government_debt','household_income']

def mapping(means,var,centers):
 rows=[]
 for mean,v in zip(means,var):
  p=[]
  for j in range(3):
   others=[k for k in range(3) if k!=j];B=2*(centers[others]-centers[j]);upper=(centers[others]**2).sum(1)-(centers[j]**2).sum()
   p.append(multivariate_normal.cdf(upper,mean=B@mean,cov=(B*v)@B.T,allow_singular=True,maxpts=200000,abseps=1e-8,releps=1e-8,rng=np.random.default_rng(20261215)))
  p=np.clip(np.array(p),0,1);assert abs(p.sum()-1)<1e-5,p;p/=p.sum();rows.append(p)
 return np.array(rows)

def main():
 cent=pd.read_csv(ROOT/'results/predictive_regime_20261201/state_centroids.csv');ref=pd.read_csv(OUT/'common_target_predictions.csv')
 data=[]
 for file in sorted((OUT/'fits').glob('*.json')):
  f=json.loads(file.read_text());s=f['survey_period'];old=json.loads((ROOT/'results/hmm_questionnaire_20261215/fits'/('indicator_fixed_days_'+s+'.json')).read_text())['fit']
  centers=cent[cent.survey_period.eq(s)&cent.country.eq('BE')].sort_values('local_state')[['centroid_z_'+x for x in FS]].to_numpy()
  for name,params,current in [('independent_HMM',f,f['current_filtered']),('KMeans_initialized_HMM',old,None)]:
   if current is None:
    # Original fitted-current posteriors are stored in the original forecast audit? Reconstruct using that model.
    from train_forecast import forward
    source=pd.read_csv(ROOT/'experiments/indicator_lag_v2_20261107/expanded_prepared/macro_context_by_country_month.csv')
    source=source[source.alignment.eq('indicator_fixed_days')];t=pd.Period(s,freq='M');current=[]
    for i,c in enumerate(params['scaler_country_order']):
     seq=source[source.country.eq(c)&source.survey_period.between(str(t-36),s)].sort_values('survey_period')[FS].to_numpy(float)
     z=(seq-np.array(params['scaler_mean'][i]))/np.array(params['scaler_std'][i])
     current.append(forward(z,np.array(params['means']),np.array(params['variances']),np.array(params['start']),np.array(params['transition']))[-1])
   M=mapping(np.array(params['means']),np.array(params['variances']),centers);A=np.array(params['transition'])
   countries=params.get('countries',params.get('scaler_country_order'))
   for i,c in enumerate(countries):
    for h in [6,12]:
     rows=ref[ref.model.eq(name)&ref.country.eq(c)&ref.survey_period.eq(s)&ref.horizon_months.eq(h)]
     if rows.empty:continue
     r=rows.iloc[0];p=np.array(current[i])@np.linalg.matrix_power(A,h)@M;p/=p.sum()
     data.append(dict(model=name,country=c,survey_period=s,horizon_months=h,y=int(r.actual_state),pred=int(p.argmax())+1,
       original_MC_pred=int(r.predicted_state),prob_max_difference=float(np.abs(p-r[['p1','p2','p3']].to_numpy(float)).max()),
       brier=float(((p-np.eye(3)[int(r.actual_state)-1])**2).sum())))
 a=pd.DataFrame(data);a.to_csv(OUT/'gaussian_region_integration_sensitivity.csv',index=False)
 results=[]
 for (h,name),g in a.groupby(['horizon_months','model']):results.append(dict(horizon_months=h,model=name,n=len(g),accuracy=float((g.pred==g.y).mean()),brier=float(g.brier.mean()),changed_classes_from4096_draw_mapping=int((g.pred!=g.original_MC_pred).sum()),max_probability_difference=float(g.prob_max_difference.max())))
 summary=pd.DataFrame(results);summary.to_csv(OUT/'gaussian_region_integration_summary.csv',index=False);print(summary.to_string(index=False),flush=True)

if __name__=='__main__':main()
