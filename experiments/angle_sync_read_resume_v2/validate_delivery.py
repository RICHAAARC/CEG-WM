"""No model/GPU: interrupted record recovery, idempotence and frozen payload."""
import ast,base64,hashlib,json,tempfile,types,zlib
from pathlib import Path
import nbformat
import run_read_resume as driver
from build_notebook import REPO,NAME
def main():
    old=nbformat.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4)
    new=nbformat.read(REPO/'notebooks'/NAME,4)
    def payload(nb):
        return next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>20000)
    assert payload(old)==payload(new)
    files=json.loads(zlib.decompress(base64.b64decode(payload(new))))
    calls=[]
    for c in new.cells:
        if c.cell_type=='code':
            tree=ast.parse(c.source)
            for n in ast.walk(tree):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run_stage' and n.args and isinstance(n.args[0],ast.Constant):calls.append(n.args[0].value)
    assert calls==['inspect','read','report','gallery']
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        states=['completed','started_unresolved','failed']
        w=types.SimpleNamespace(cases=lambda:list(range(4)),path_for=lambda r,c:r/f'{c}.json',meta=lambda c:{'case_id':str(c)})
        for i,s in enumerate(states):(root/f'{i}.json').write_text(json.dumps({'case_id':str(i),'status':s}))
        protected={i:(root/f'{i}.json').read_bytes() for i in (0,2)}
        interrupted=(root/'1.json').read_bytes()
        counts=driver.recover_interrupted(w,root)
        assert counts==dict(completed=1,failed=1,missing=1,archived_interrupted=1)
        assert not (root/'1.json').exists()
        archives=list((root/'read_resume_history').glob('*/result.json'))
        assert len(archives)==1 and archives[0].read_bytes()==interrupted
        assert driver.recover_interrupted(w,root)['archived_interrupted']==0
        (root/'1.json').write_text(json.dumps({'case_id':'1','status':'completed'}))
        assert driver.recover_interrupted(w,root)['completed']==2
        assert all((root/f'{i}.json').read_bytes()==v for i,v in protected.items())
        (root/'3.json').write_text('{broken')
        try:driver.recover_interrupted(w,root)
        except json.JSONDecodeError:pass
        else:raise AssertionError('Corrupt records must stop, not silently retry')
    out={'scope':'CPU recovery fixture and notebook structure; no real VAE/Colab run',
        'frozen_payload_identical':True,'stages':calls,'interrupted_archived_before_retry':True,
        'completed_and_failed_unchanged':True,'idempotent_recovery':True,'corrupt_record_rejected':True,
        'cells_compiled':sum(c.cell_type=='code' for c in new.cells)}
    (Path(__file__).parent/'validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
