"""Engineering checks for split isolation and frozen one-pass inference."""
import copy
import importlib.util
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import universal as u
from learning import SharedWriter, model_hash, train_shared, write_once
from roster import validate_roster

pytestmark = pytest.mark.quick


@pytest.fixture
def cfg():
    torch.set_num_threads(2)
    return u.protocol(True)[0]


def items(cfg):
    generator = torch.Generator().manual_seed(444)
    return [{"id": f"train{i}", "split": "train", "z": .4+.2*torch.rand(1, 3, 128, 128, generator=generator),
             "clean": None} for i in range(3)]


def test_roster_and_template_match_old_route():
    cfg, rows = u.protocol()
    old = u.legacy.load_cfg()
    assert len(rows) == 52
    assert {x['id'] for x in rows if x['id'].startswith('source')} == {'source01','source02','source03','source04'}
    assert all(x['split'] == 'dev' for x in rows if x['id'].startswith('source'))
    assert np.array_equal(u.core.reference_field(cfg), u.core.reference_field(old))
    for field in ('attack_angles','score_threshold','identity_margin','psnr_min_db'):
        assert cfg[field] == old[field]
    bad = copy.deepcopy(rows)
    bad[-1]['source_group'] = bad[0]['source_group']
    with pytest.raises(ValueError, match='family'):
        validate_roster(bad, cfg)


def test_training_rejects_dev_and_test(cfg, tmp_path):
    writer = SharedWriter(cfg)
    for split in ('dev','test'):
        with pytest.raises(ValueError, match='train sources only'):
            train_shared(writer, lambda x:x, [{'split':split}], cfg, tmp_path/'no.pt', 'id')
    assert not (tmp_path/'no.pt').exists()


def test_resume_matches_uninterrupted_shared_training(cfg, tmp_path):
    data = items(cfg)
    for item in data:
        item['clean'] = item['z'].clone()
    torch.manual_seed(66)
    uninterrupted = SharedWriter(cfg)
    torch.manual_seed(66)
    resumed = SharedWriter(cfg)
    before = model_hash(uninterrupted)
    decode = lambda x:x.clamp(0,1)
    train_shared(uninterrupted, decode, data, cfg, tmp_path/'full.pt', 'frozen')
    assert train_shared(resumed, decode, data, cfg, tmp_path/'resume.pt', 'frozen', stop_after=4) == 4
    assert train_shared(resumed, decode, data, cfg, tmp_path/'resume.pt', 'frozen') == 8
    assert model_hash(uninterrupted) == model_hash(resumed) != before
    with pytest.raises(ValueError, match='identity'):
        train_shared(resumed, decode, data, cfg, tmp_path/'resume.pt', 'different')


def test_one_pass_no_gradient_no_mutation(cfg):
    writer = SharedWriter(cfg).eval().requires_grad_(False)
    before = model_hash(writer)
    calls = []
    handle = writer.register_forward_hook(lambda *args:calls.append('writer'))
    decode_calls = []
    def decode(z):
        assert not torch.is_grad_enabled()
        decode_calls.append(1)
        return z.clamp(0,1)
    z = torch.full((1,3,128,128), .5)
    result, cost = write_once(writer,z,decode)
    handle.remove()
    assert len(calls) == len(decode_calls) == 1
    assert cost['adaptation_updates'] == 0 and cost['writer_forward_calls'] == 1
    assert not cost['gradient_enabled'] and not result.requires_grad
    assert model_hash(writer) == before
    assert list(inspect.signature(write_once).parameters) == ['writer','z','decode']


def test_nonfrozen_inference_is_rejected(cfg):
    with pytest.raises(ValueError, match='frozen'):
        write_once(SharedWriter(cfg), torch.full((1,3,128,128), .5), lambda x:x)


def test_checkpoint_final_step_only(cfg,tmp_path):
    root,cache=tmp_path/'root',tmp_path/'cache'
    root.mkdir(); cache.mkdir()
    cfg, rows=u.protocol(True)
    u.atomic_json(root/'run.json', {'identity':{'environment':{'mode':'synthetic_engineering_only'},'config':cfg}})
    u.synthetic_cache(cache,cfg,rows)
    u.prepare(cache,cfg,rows,lambda x:x,'cpu')
    u.train(root,cache,cfg,rows,'cpu',lambda x:x)
    model=u.frozen_writer(root,cache,cfg,rows,'cpu')
    assert not model.training
    saved=torch.load(root/'final_writer.pt',weights_only=True)
    assert saved['step']==8
    original=u.file_hash(root/'final_writer.pt')
    u.train(root,cache,cfg,rows,'cpu',lambda x:x)
    assert u.file_hash(root/'final_writer.pt')==original
    summary=u.evaluate_split(root,cache,cfg,rows,'test','cpu',lambda x:x)
    assert summary['planned_sources']==3 and summary['completed_sources']==3
    assert summary['planned_marked_conditions']==39
    assert u.file_hash(root/'final_writer.pt')==original
    # Test images never change the writer; missing data remains in the denominator.
    test=next(r for r in rows if r['split']=='test')
    (u.source_dir(cache,test)/'prepared.json').unlink()
    summary=u.evaluate_split(root,cache,cfg,rows,'test','cpu',lambda x:x)
    assert summary['planned_sources']==3 and summary['completed_sources']==2
    assert summary['status']=='incomplete' and test['id'] in summary['missing_sources']


def test_old_cache_import_is_read_only(tmp_path):
    cfg,rows=u.protocol()
    source=next(r for r in rows if r['id']=='source01')
    base=tmp_path/'old'; old=base/'old-run'; cache=tmp_path/'new'
    (old/source['id']).mkdir(parents=True)
    env={'packages':{'torch':'fixture'},'python':'fixture','gpu':'fixture','generation_dtype':'bfloat16','mode':'sd35_real'}
    identity={**env,'config':cfg,'code':{'core.py':u.file_hash(u.core.__file__),'runner.py':u.file_hash(u.legacy.__file__)}}
    u.atomic_json(base/'latest_run.json',{'root':str(old)})
    u.atomic_json(old/'run.json',{'identity':identity})
    z=old/source['id']/'z.pt'; u.legacy.save_tensor(z,torch.zeros(1,16,64,64))
    u.legacy.record_files(old,source['id']+'/generated.json',[z],source={k:source[k] for k in ('id','seed','prompt')})
    before={str(p.relative_to(base)):u.file_hash(p) for p in base.rglob('*') if p.is_file()}
    assert u.import_legacy(cache,source,cfg,env,base)
    after={str(p.relative_to(base)):u.file_hash(p) for p in base.rglob('*') if p.is_file()}
    assert before==after
    assert u.source_verified(cache,source)
    assert not u.import_legacy(cache,source,cfg,{**env,'gpu':'different'},base)
