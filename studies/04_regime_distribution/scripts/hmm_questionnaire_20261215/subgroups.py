import os
"""Matched descriptive subgroup differences; small cells are not significance claims."""
from pathlib import Path
import numpy as np
import pandas as pd

CODE_ROOT=next(p for p in Path(__file__).resolve().parents if (p/'studies/README.md').is_file() and (p/'scripts').is_dir())
ROOT=Path(os.environ.get('ECB_CES_WORKSPACE',str(CODE_ROOT))).expanduser().resolve();OUT=ROOT/'results/hmm_questionnaire_20261215';PC=[f'p{k}' for k in range(1,6)]

def main():
 raw=pd.read_csv(OUT/'all_predictions.csv',low_memory=False)
 cal=pd.read_csv(OUT/'calibration_cache/temp+class_bias.csv',low_memory=False)
 datasets=[('raw','all49',raw),('raw','evaluation25',raw[raw.survey_period>='2024-09'])]
 datasets.extend((design+'_temp+class_bias','evaluation25',g) for design,g in cal.groupby('design'))
 rows=[]
 for design,split,d in datasets:
  for arm,g in d[d.representation.isin(['kmeans','hmm'])].groupby('original_condition'):
   k=g[g.representation.eq('kmeans')].set_index('row_id');h=g[g.representation.eq('hmm')].set_index('row_id').loc[k.index]
   y=k.c3110.to_numpy(int);kc=k[PC].to_numpy().argmax(1)+1==y;hc=h[PC].to_numpy().argmax(1)+1==y
   for col in ['country','survey_period','answer_changed_from_previous','hmm_changed_since_prior_context','kmeans_changed_since_prior_context']:
    for label in k[col].dropna().unique():
     ix=k[col].eq(label).to_numpy();n=int(ix.sum())
     rows.append(dict(design=design,split=split,condition=arm,grouping=col,group=str(label),n=n,
      kmeans_accuracy=float(kc[ix].mean()),hmm_accuracy=float(hc[ix].mean()),difference_pp=float((hc[ix].astype(float)-kc[ix]).mean()*100),
      hmm_wins=int((hc[ix]&~kc[ix]).sum()),hmm_losses=int((kc[ix]&~hc[ix]).sum())))
 pd.DataFrame(rows).to_csv(OUT/'paired_subgroups.csv',index=False)
 print('Saved subgroup contrasts',len(rows),flush=True)

if __name__=='__main__':main()
