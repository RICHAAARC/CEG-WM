"""Adapt only the prior fixture roster and counts; retain full Run-all and resume checks."""
from pathlib import Path
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'angle_sync_ref_fine_v1'
t=(OLD/'validate_notebook.py').read_text(encoding='utf-8')
for before,after in (
    ('CEG_WM_AngleSync_048_ZeroRef_FineSearch_Colab.ipynb','CEG_WM_AngleSync_048_FineSearch_Confirm12_Colab.ipynb'),
    ('/content/angle_sync_ref_fine_v1','/content/angle_sync_ref_fine_confirm_v1'),
    ('/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-v1','/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-confirm-v1'),
    ('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1/runs/a046a31ccf045d1c3505','/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1/runs/e83a4c494a1696d0831a'),
    ("for angle in f.design()['attack_angles']:","for angle in f.design()['legacy_angles']:"),
    ("==80 and len(summary['comparison'])==20","==480 and len(summary['comparison'])==40"),
    ("'completed_conditions':80","'completed_conditions':480"),("'comparison_rows':20","'comparison_rows':40")
):t=t.replace(before,after)
start=t.index("    f.a.atomic_json(source/'run.json'")
end=t.index("    f.a.atomic_json(source/'summary.json'",start)
t=t[:start]+"    f.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only',**f.a.read(worker/'source_method.json')})\n"+t[end:]
(HERE/'validate_notebook.py').write_text(t,encoding='utf-8')
t=(OLD/'test_fine.py').read_text(encoding='utf-8')
t=t.replace("len(summary['missing_or_failed'])==80","len(summary['missing_or_failed'])==480").replace("x['planned']==4","x['planned']==12")
t+='''

def test_float_angle_paths_do_not_collide():
    paths=[f.result_path(Path('/unused'),'s','a',x) for x in f.design()['attack_angles']]
    assert len(set(paths))==8 and len(f.cases())==480
    assert f.design()['legacy_angles']==[0,10,9,11]
    assert f.design()['attack_angles'][4:]==[8.7,9.3,10.7,11.3]

def test_only_legacy_attacks_are_source_inputs(tmp_path):
    paths=f.source_paths(tmp_path)
    assert len(paths)==842
    assert sum(p.name=='attacked.png' for p in paths)==240
    assert not any('8.7' in str(p) for p in paths)
'''
(HERE/'test_fine.py').write_text(t,encoding='utf-8')
