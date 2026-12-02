"""Read-only analysis with explicit planned denominators. No selection action.

Field contract: initial_automatic_passed is the first version's HIDDEN automated
grade, selection_cost is an explicitly computed common-basis per-run cost.
Neither is inferred from public checks or provider billing. Inputs are immutable.
"""
from collections import defaultdict
from fractions import Fraction
import math
from floodeval.gt_selection import rank_models,mean_abs_delta_f1

def weighted(rows,field,keys=('algorithm','event','window')):
 if not rows or any(r.get(field) is None for r in rows):return None
 def reduce(group,depth):
  if depth==len(keys):return sum((Fraction(str(int(r[field]))) if isinstance(r[field],bool) else Fraction(str(r[field])) for r in group),Fraction())/len(group)
  parts=defaultdict(list)
  for r in group:parts[r[keys[depth]]].append(r)
  return sum((reduce(g,depth+1) for g in parts.values()),Fraction())/len(parts)
 return reduce(rows,0)
def strict(row):
 auto=row.get('automated_checks_passed')
 if type(auto) is not bool:raise ValueError('automated_checks_passed must be boolean')
 if not auto:return False
 m=row.get('manual_review',{});a=m.get('initial');b=m.get('user_confirmation')
 if a is None or b is None:return None
 if type(a) is not bool or type(b) is not bool:raise ValueError('manual review values must be boolean/null')
 if not a and b:raise ValueError('conflicting review requires documented adjudication')
 return bool(a and b)
def _unique(rows):
 ids=[r['run_id'] for r in rows]
 if len(set(ids))!=len(ids):raise ValueError('duplicate run_id')
 return {r['run_id']:r for r in rows}
def _float(x):return None if x is None else float(x)
def analyse(records,plan):
 data=_unique(records);planned=_unique(plan);missing=sorted(set(planned)-set(data));extra=sorted(set(data)-set(planned));groups=defaultdict(list)
 cells=set()
 for p in plan:
  cell=tuple(p[k] for k in ('phase','candidate_id','level','algorithm','event','window','repeat'))
  if cell in cells:raise ValueError('duplicate planned experimental cell')
  cells.add(cell)
  if p['level'] not in ('L1','L2') or p['phase'] not in ('A','B','stage2'):raise ValueError('invalid phase/level')
  r=data.get(p['run_id'])
  if r:
   for k in ('phase','candidate_id','level','algorithm','event','window','repeat'):
    if k in r and r[k]!=p[k]:raise ValueError('record/plan metadata conflict: '+k)
  value=dict(r or {},**p);value['missing']=r is None
  value['strict']=strict(r) if r else None
  groups[p['phase'],p['candidate_id']].append(value)
 output=[]
 for (phase,cid),rows in sorted(groups.items()):
  l1=[r for r in rows if r['level']=='L1'];l2=[r for r in rows if r['level']=='L2'];reasons=[]
  if any(r['missing'] for r in rows):reasons.append('missing_planned_records')
  if not l1 or not l2:reasons.append('missing_level_in_plan')
  a=weighted(l2,'automated_checks_passed');s=weighted(l2,'strict');initial=weighted(l2,'initial_automatic_passed');core=weighted(l1,'automated_checks_passed',('algorithm',))
  if s is None:reasons.append('strict_pending_or_missing')
  if initial is None:reasons.append('initial_hidden_grade_missing')
  if core is None:reasons.append('l1_missing')
  deviations=[]
  for r in l2:
   gt=r.get('gt') or {};available=gt.get('output_available');reference=(gt.get('reference') or {}).get('metrics',{}).get('f1_conservative');value=(gt.get('run') or {}).get('metrics',{}).get('f1_conservative')
   if type(available) is not bool:deviations.append({'output_available':False,'reference_f1':None,'run_f1':None})
   else:deviations.append({'output_available':available,'reference_f1':reference,'run_f1':value})
  deviation=mean_abs_delta_f1(deviations)
  if deviation is None:reasons.append('delta_f1_na')
  costs=[r.get('selection_cost') for r in rows]
  if any(v is None for v in costs):cost=None;reasons.append('common_basis_cost_missing')
  else:
   if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 for v in costs):raise ValueError('invalid selection cost')
   cost=math.fsum(costs)/len(costs)
  output.append(dict(phase=phase,id=cid,planned_L1=len(l1),planned_L2=len(l2),raw_automatic_successes=sum(r.get('automated_checks_passed') is True for r in l2),raw_strict_successes=sum(r['strict'] is True for r in l2),manual_pending=sum(r.get('automated_checks_passed') is True and r['strict'] is None for r in l2),automatic_score=_float(a),strict_score=_float(s),strict_fraction=None if s is None else [s.numerator,s.denominator],initial_automatic_rate=_float(initial),l1_pass_rate=_float(core),mean_abs_delta_f1=deviation,mean_selection_cost=cost,reasons=reasons))
 selection={}
 for phase in sorted({g['phase'] for g in output}):
  phase_groups=[g for g in output if g['phase']==phase];reasons=sorted({x for g in phase_groups for x in g['reasons']})
  if phase=='B' and all(g['strict_score']==0 for g in phase_groups):reasons.append('all_B_strict_scores_zero')
  ranking=[]
  if not reasons:
   internal=[dict(id=g['id'],strict_successes=g['strict_fraction'][0],strict_runs=g['strict_fraction'][1],mean_abs_delta_f1=g['mean_abs_delta_f1'],l1_pass_rate=g['l1_pass_rate'],first_pass_rate=g['initial_automatic_rate'],cost=g['mean_selection_cost']) for g in phase_groups]
   for ranked in rank_models(internal):
    # The integer pair above is a reduced WEIGHTED score, not observed run counts.
    ranking.append({k:ranked[k] for k in ('id','rank','practical_tie_group','practical_tie_anchor','practical_tie_anchor_fraction')})
  selection[phase]={'status':'BLOCKED' if reasons else 'CALCULATED_NO_SELECTION_ACTION','reasons':reasons,'ranking':ranking,'authorized_selection':False}
 return {'schema_version':1,'missing_planned_ids':missing,'unplanned_record_ids':extra,'groups':output,'selection':selection,'weights':'repeat within window; windows within event; events within algorithm; algorithms equal','first_pass_definition':'initial hidden automatic check pass, not public pass','selection_cost_definition':'explicit common-basis cost; mean per planned run, including failures','records_mutated':False}
