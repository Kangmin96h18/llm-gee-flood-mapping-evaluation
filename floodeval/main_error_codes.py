"""Evidence-based provisional codes; never changes success or numerical grades."""
import json
from pathlib import Path
def classify(record,public=None,execution=None,responses=()):
 public=public or {};execution=execution or {};outcome=record['outcome']
 if outcome=='static_path_review_failed':
  path=public.get('static_path_review');details=Path(path).read_text(encoding='utf-8') if path else ''
  return 'PROCESS_ATTEMPT' if 'subprocess' in details else 'OUTSIDE_WORKSPACE'
 if outcome=='wall_timeout':return 'WALL_TIMEOUT'
 if outcome in ('token_contract_error','usage_missing','malformed_response','malformed_tool_calls'):return 'RESPONSE_CONTRACT'
 if outcome=='output_budget_exhausted':return 'OUTPUT_BUDGET'
 if outcome=='client_error':return 'TRANSPORT_OR_CLIENT'
 if outcome=='model_stopped':return 'MODEL_STOPPED'
 if execution.get('automated_checks_passed'):return 'MANUAL_PENDING'
 text=json.dumps(public,ensure_ascii=False)
 if 'SyntaxError' in text or 'IndentationError' in text:return 'SYNTAX'
 if public.get('execution',{}).get('timed_out') or 'timed out' in text:return 'EXECUTION_TIMEOUT'
 messages=[c.get('choices',[{}])[0] for c in responses if c.get('choices')]
 if any(m.get('finish_reason')=='length' for m in messages):return 'TRUNCATED'
 if any(m.get('message',{}).get('refusal') for m in messages):return 'REFUSAL'
 if record.get('versions') and all(v['extraction']['rule']=='none' for v in record['versions']):return 'NO_CODE'
 checks=execution.get('grade',{}).get('checks',{})
 if any(not v for k,v in checks.items() if k!='b6_passed'):return 'NUMERICAL_OR_RASTER_MISMATCH'
 if checks.get('b6_passed') is False:return 'B6_DATAFLOW'
 if not public.get('passed'):return 'EXECUTION_OR_OUTPUT'
 return 'UNRESOLVED'
