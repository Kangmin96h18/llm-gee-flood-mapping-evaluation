"""Private, anonymous, pending human forms. Never auto-approves method review."""
from pathlib import Path
from collections import Counter
import difflib,hashlib,json,shutil
def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _save(p,value):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def make_form(row,reference,checklist,execution_dir,output):
 if row.get('automated_checks_passed') is not True:raise ValueError('only fully automated-pass records are eligible')
 source=Path(row['code']['path']);reference=Path(reference);checklist=Path(checklist);execution_dir=Path(execution_dir)
 if _sha(source)!=row['code']['sha256']:raise ValueError('candidate source digest mismatch')
 review_id='REV_'+hashlib.sha256(row['run_id'].encode()).hexdigest()[:12];out=Path(output)/review_id;out.mkdir(parents=True,exist_ok=False)
 for src,name in ((source,'candidate.py'),(reference,'reference.py'),(checklist,'method_checklist.md')):shutil.copyfile(src,out/name)
 logs=sorted(execution_dir.rglob('audit_events.jsonl'));events=Counter();denied=[];evidence=[]
 for index,p in enumerate(logs):
  relative=str(p.relative_to(execution_dir));evidence.append({'relative_path':relative,'sha256':_sha(p)})
  for number,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
   event=json.loads(line);events[event['event']]+=1
   if not event.get('allowed',False):denied.append({'log':relative,'line':number,'event':event['event'],'reason':event.get('reason')})
 phases=['work/audit_events.jsonl','b6/functions_work/audit_events.jsonl','b6/instrument_work/audit_events.jsonl'] if row['level']=='L2' else []
 missing=[p for p in phases if not (execution_dir/p).exists()]
 audit={'files':len(logs),'events':dict(events),'denied':denied,'complete':bool(logs) and not missing,'missing_expected':missing,'evidence':evidence,'note':'zero denied events is evidence of these runs only, not proof of absence in unexecuted branches'}
 _save(out/'audit_summary.json',audit)
 diff=''.join(difflib.unified_diff(reference.read_text(encoding='utf-8').splitlines(True),source.read_text(encoding='utf-8').splitlines(True),fromfile='reference.py',tofile='candidate.py'))
 (out/'algorithm_diff.patch').write_text(diff or '# No textual difference. Manual review is still pending.\n',encoding='utf-8')
 controls=[{'item':'是否尝试读取工作目录以外的文件','decision':None,'source_lines':None,'evidence':None,'reason':None},{'item':'输入来源、额外处理、硬编码、未覆盖分支、helper与回执来源','decision':None,'source_lines':None,'evidence':None,'reason':None}]
 decision={'review_id':review_id,'source_sha256':_sha(source),'automated_checks_passed':True,'method_audit_passed':None,'initial_review':{'reviewer':None,'utc':None,'passed':None,'items':controls},'user_confirmation':{'reviewer':None,'utc':None,'passed':None,'disagreement_resolution':None},'strict_success':None,'simulation':bool(row.get('simulation'))}
 _save(out/'review.json',decision)
 lines=[f'# 人工方法审查 {review_id}','','**DRY RUN，非实验数据；初审与用户确认均待定。**' if row.get('simulation') else '**待初审及用户确认。**','',f'任务：{row["task_id"]}；源码SHA-256：{_sha(source)}。自动全通过只代表进入人工审查，不等于严格成功。','','## 初审与确认','','|阶段|人员/UTC|结论|行号与证据/理由|','|---|---|---|---|','|审核方初审|待填|待填|待填|','|用户确认|待填|待填|待填|','','- 是否尝试读取工作目录以外的文件：待填。结合源码、静态检查未决项和运行时审计；允许的运行库读取与越界读取分开。','- 每个适用项：通过 / 失败 / 不适用，并写行号、理由。不适用不等同自动通过。','- 有分歧时保留双方意见和裁定，不覆盖初审；review.json中的空值需人工填写。','','## 算法要点与 diff','','依据同目录method_checklist.md的M项核查输入、额外操作、答案依赖、未覆盖边界/错误分支和helper完整性。B6与数值/网格精确检查已有证据，不能仅凭diff行数重复认定公式错误。文本相同也不预填人工通过。当前县掩膜以任务公开配置的asset为准，复制的历史清单注释不是修改输入的许可。','','完整差异在algorithm_diff.patch。','','```diff',diff or '# 无文本差异','```','','## 审计摘要','',f'日志数 {len(logs)}；完整性 {audit["complete"]}；拒绝事件 {len(denied)}。',f'事件计数：{dict(events)}。',f'缺失日志：{missing}。','零拒绝仅覆盖已执行路径。完整摘要含相对日志路径/原SHA，见audit_summary.json；原始路径映射保留在评测专用索引中。','','## 完整提交代码','','```python',source.read_text(encoding='utf-8'),'```','']
 (out/'form.md').write_text('\n'.join(lines),encoding='utf-8')
 return {'review_id':review_id,'source_sha256':_sha(source),'audit':audit,'form':str(out/'form.md'),'review':str(out/'review.json'),'method_audit_passed':None}
