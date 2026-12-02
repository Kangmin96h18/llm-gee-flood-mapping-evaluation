"""Future user-run acceptance: reads and permission queries only. No mutations."""
import argparse,contextlib,datetime,hashlib,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from floodeval.main_identity import config_from_env
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',required=True);ap.add_argument('--run-number',type=int,required=True);ap.add_argument('--inputs',type=Path,default=ROOT/'evaluator_only/stage2_sealed/longrun_20261027/identity_preparation/required_inputs.json');args=ap.parse_args()
 if args.run_number<1 or not args.batch.strip():raise ValueError('nonempty registered batch and positive within-batch run number required')
 config=config_from_env()
 if config['mode']!='service_account':raise ValueError('acceptance requires service_account; personal fallback is prohibited')
 inputs=json.loads(args.inputs.read_text(encoding='utf-8'));stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out=ROOT/'evaluator_only/stage2_sealed/identity_acceptance'/stamp;out.mkdir(parents=True)
 def save(name,obj):
  with (out/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
 plan={'batch':args.batch,'run_number':args.run_number,'cap':None,'counting_policy':'B19/S2.7 registered batches; no total run limit','purpose':'Service identity reads and non-mutating permissions acceptance','inputs_sha256':hashlib.sha256(args.inputs.read_bytes()).hexdigest(),'account':config['email'],'project':config['project'],'operations':['read','compute','local_download','testIamPermissions'],'explicitly_not_attempted':['asset create','asset update','asset delete','Drive export','GCS export']}
 save('plan.json',plan);digest=hashlib.sha256((out/'plan.json').read_bytes()).hexdigest();(out/'plan.sha256').write_text(digest+'  plan.json\n')
 started=time.monotonic();result={'status':'FAILED','run_number':args.run_number,'plan_sha256':digest}
 with (out/'console.log').open('x',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
  print('GEE_BATCH',args.batch,'RUN',args.run_number,'NO TOTAL CAP; SERVICE ACCOUNT; PLAN SHA',digest)
  try:
   import ee,urllib.request
   from google.oauth2 import service_account
   from google.auth.transport.requests import AuthorizedSession
   cred=service_account.Credentials.from_service_account_file(config['key_file'],scopes=['https://www.googleapis.com/auth/earthengine','https://www.googleapis.com/auth/cloud-platform'])
   if cred.service_account_email!=config['email']:raise ValueError('key account and configured account disagree')
   ee.Initialize(cred,project=config['project']);session=AuthorizedSession(cred)
   def post(url,permissions):
    r=session.post(url,json={'permissions':permissions},timeout=60);r.raise_for_status();return r.json().get('permissions',[])
   queried=inputs['required_permissions']+inputs['forbidden_permissions']
   got=post('https://cloudresourcemanager.googleapis.com/v1/projects/'+config['project']+':testIamPermissions',queried)
   missing=sorted(set(inputs['required_permissions'])-set(got));excess=sorted(set(inputs['forbidden_permissions'])&set(got))
   asset_checks=[]
   for asset in inputs['assets']:
    meta=ee.data.getAsset(asset)
    grants=post('https://earthengine.googleapis.com/v1/'+asset+':testIamPermissions',['earthengine.assets.get','earthengine.assets.update','earthengine.assets.delete','earthengine.assets.setIamPolicy'])
    unsafe=set(grants)&{'earthengine.assets.update','earthengine.assets.delete','earthengine.assets.setIamPolicy'}
    asset_checks.append({'asset':asset,'type':meta['type'],'permissions':grants,'passed':not unsafe and 'earthengine.assets.get' in grants})
   image_checks=[{'image':i,'bands':ee.Image(i).bandNames().getInfo()} for i in inputs['images']]
   jrc=ee.ImageCollection(inputs['jrc_collection']).filter(ee.Filter.eq('year',2016)).first();jrc_bands=jrc.bandNames().getInfo();obs=ee.Image(inputs['jrc_metadata']).bandNames().getInfo()
   url=ee.Image.constant(1).toByte().getDownloadURL({'crs':'EPSG:5070','crs_transform':[10,0,49850,0,-10,788420],'dimensions':'1x1','format':'GEO_TIFF'})
   with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
   (out/'one_pixel_download.tif').write_bytes(data)
   passed=not missing and not excess and all(x['passed'] for x in asset_checks) and all('VV' in x['bands'] for x in image_checks) and 'waterClass' in jrc_bands and 'valid_obs' in obs and len(data)>0
   result.update(status='PASS_PERMISSION_EVIDENCE' if passed else 'FAILED',missing=missing,forbidden_granted=excess,project_permissions=got,assets=asset_checks,images=image_checks,local_download_bytes=len(data),write_delete_export_tests='NOT_ATTEMPTED: absent required permissions are evidence; no mutating request issued',limitation='testIamPermissions is diagnostic, not an authorization boundary; cloud IAM enforces actual operations')
  except Exception as e:traceback.print_exc();result['error']=type(e).__name__+': '+str(e)
  result['elapsed_seconds']=time.monotonic()-started;save('result.json',result);print(json.dumps(result,ensure_ascii=False))
 print('ACCEPTANCE',result['status'],str(out));return 0 if result['status']=='PASS_PERMISSION_EVIDENCE' else 1
if __name__=='__main__':sys.exit(main())
