"""Notebook schema, code and embedded payload checks; no model/network calls."""
import hashlib,json,tempfile
from pathlib import Path
import nbformat
import build_notebook

def validate():
 path=build_notebook.REPO/'notebooks'/build_notebook.NAME
 nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
 code=[c.source for c in nb.cells if c.cell_type=='code']
 assert code[0]=="from google.colab import drive\ndrive.mount('/content/drive')"
 for i,c in enumerate(code):compile(c,f'cell{i}','exec')
 payload=next(c for c in code if c.startswith('FILES='))
 import base64,zlib
 with tempfile.TemporaryDirectory() as tmp:
  env=dict(json=json,base64=base64,zlib=zlib,hashlib=hashlib,WORK=Path(tmp))
  exec(payload,env)
  for name in env['FILES']:
   assert (Path(tmp)/name).read_text()==(build_notebook.HERE/name).read_text(encoding='utf-8-sig')
  assert len(env['FILES'])==14
 assert "DEVICE='cpu'" in code[1]
 assert all(c.get('execution_count') is None and not c.get('outputs') for c in nb.cells if c.cell_type=='code')
 print(json.dumps(dict(status='ENGINEERING_PASS_ONLY',code_cells=len(code),embedded_files=14,real_model_calls=0),indent=2))

if __name__=='__main__':validate()
