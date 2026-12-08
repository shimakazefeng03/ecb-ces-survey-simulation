"""Extract actual saved repeated statements and verify supplied history; no inference."""
from pathlib import Path
import json,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/regime_representation_720_20261201'
def norm(s):return re.sub(r'\s+',' ',str(s).lower()).strip()
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 r=pd.read_csv(ROOT/'results/regime_representation_study_20261201/reason_summaries.csv')
 h=r[r.source.eq('history')].copy();h['normalized']=h.summary.map(norm)
 meta=pd.read_csv(ROOT/'experiments/regime_representation_study_20261201/respondent_inputs_no_current_labels.csv').set_index('row_id')
 pred=pd.read_csv(ROOT/'results/regime_representation_study_20261201/predictions_and_reasons.csv').set_index(['row_id','condition'])
 counts=h.groupby(['arm','normalized']).agg(n=('row_id','size'),different_people=('row_id','nunique')).reset_index()
 counts=counts[counts.different_people.ge(2)].sort_values(['n','arm'],ascending=[False,True])
 groups=[]
 for phrase in ["stay about the same","same pessimistic answer","most recent answer moved"]:
  matching=counts[counts.normalized.str.contains(phrase,regex=False)]
  if not matching.empty:groups.append(next(matching.itertuples()))
 cases=[];blocks=[]
 for number,x in enumerate(groups,1):
  g=h[h.arm.eq(x.arm)&h.normalized.eq(x.normalized)]
  chosen=g.sort_values(['country','survey_period','row_id']).groupby('country',group_keys=False).head(1).head(3)
  if len(chosen)<2:chosen=g.head(3)
  quote=g.iloc[0].summary
  blocks.append(f'## Example {number}: exact repeated statement\n\nInput arm: `{x.arm}`. The normalized statement occurred for **{x.different_people} different respondents** within that arm in the original 180-row diagnostic panel.\n\n> {quote}\n\n| Country | Survey month | Age | Income quintile | Prior answers (latest first) | Predicted answer |\n|---|---|---|---|---|---|')
  for a in chosen.itertuples():
   m=meta.loc[a.row_id];p=pred.loc[(a.row_id,a.arm)]
   vals=[int(m[f'c3110_history{i}_value']) if pd.notna(m[f'c3110_history{i}_value']) else None for i in range(1,4)]
   periods=[m[f'c3110_history{i}_period'] if pd.notna(m[f'c3110_history{i}_period']) else '' for i in range(1,4)]
   choice=int(p[[f'p{i}' for i in range(1,6)]].astype(float).to_numpy().argmax())+1
   expected=3 if 'stay about the same' in x.normalized else 2 if 'pessimistic' in x.normalized else None
   consistent=all(v==expected for v in vals) if expected else None
   cases.append(dict(example=number,arm=a.arm,statement=quote,statement_count_in_arm=int(x.n),row_id=a.row_id,country=a.country,survey_period=a.survey_period,age_group=m.age_group,income_quintile=m.income_quintile,history_values=json.dumps(vals),history_periods=json.dumps(periods),claim_consistent_with_three_saved_answers=consistent,predicted_answer=choice,evidence_quote=a.evidence,full_reasons_json=p.reasons_json))
   blocks.append(f'| {a.country} | {a.survey_period} | {m.age_group} | {m.income_quintile} | {vals} | {choice} |')
  blocks.append('\nThe repeated history argument can be appropriate when the prior-answer pattern is the same. Different countries or demographics do not require a different conclusion from identical answer histories. Other factors in the full explanation may differ. This does not prove faithful internal reasoning or verified household motives.\n')
 pd.DataFrame(cases).to_csv(OUT/'reason_repetition_examples.csv',index=False)
 summary=[]
 for arm,g in h.groupby('arm'):
  duplicate=g.normalized.duplicated(keep=False)
  summary.append(dict(arm=arm,n_history_factors=len(g),factors_in_repeated_statement_groups=int(duplicate.sum()),duplicate_factor_share=float(duplicate.mean())))
 pd.DataFrame(summary).to_csv(OUT/'original_180_history_factor_repeat_rates.csv',index=False)
 text='''# Examples of Repeated LLM Explanation Statements

These are exact statements retrieved from saved LLM responses, not invented examples. They describe the original 180-row seven-arm experiment; the new 720-row validation is scored separately. Comparison is within each arm and across different respondents. The audit normalizes letter case and whitespace; it does not replace the substantive wording.

The previously reported 13%-20% refers to the share of **history-factor statements belonging to a repeated-text group**, counting every member of that group. It is not the share of complete explanations that are identical. Full explanations concatenate multiple factors and were not exact duplicates in the original audit. Repeated text can reflect a shared legitimate signal; textual uniqueness alone cannot establish personalized or faithful reasoning. The phrase 'strongest predictor' is the LLM's statement, not an estimated feature-importance statistic.

Answer codes: 1=a lot worse, 2=a little worse, 3=about the same, 4=a little better, 5=a lot better. Income quintile 1 is lowest and 5 highest within the respondent's country. The inputs listed below are previously supplied history and demographics; current observed answers are not model inputs.

'''+ '\n'.join(blocks)
 (OUT/'EXPLANATION_EXAMPLES.md').write_text(text)
 print(pd.DataFrame(cases)[['example','arm','country','survey_period','age_group','income_quintile','history_values','claim_consistent_with_three_saved_answers']].to_string(index=False))
 print('Saved exact quotes, context and complete explanations:',OUT/'EXPLANATION_EXAMPLES.md')
if __name__=='__main__':main()
