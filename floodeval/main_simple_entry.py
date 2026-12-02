"""Trusted bootstrap copied to each work; credentials loaded before model hook."""
import json,os,sys
from pathlib import Path
def main():
 import ee,numpy,rasterio
 from _identity_worker import install_ee_identity
 config=json.loads(os.environ.pop('FLOODEVAL_IDENTITY_CONFIG'))
 install_ee_identity(ee,config)
 source=Path(sys.argv[1]).resolve();code=source.read_text(encoding='utf-8')
 from _audit_guard import install
 install(Path.cwd())
 sys.argv=[str(source)]
 exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source)})
if __name__=='__main__':main()
