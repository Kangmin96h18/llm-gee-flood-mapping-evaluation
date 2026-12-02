"""Cooperative operator stop, checked only at safe operation boundaries."""
from pathlib import Path
class StopRequested(BaseException):
 def __init__(self,path,stage):
  self.code='STOP_FLAG';self.detail=f'Stop flag {path}; boundary={stage}';self.path=str(path);self.stage=stage
  super().__init__(self.detail)
class StopSignal:
 def __init__(self,path):self.path=Path(path);self.seen=False
 def check(self,stage):
  self.seen=self.seen or self.path.exists()
  if self.seen:raise StopRequested(self.path,stage)
