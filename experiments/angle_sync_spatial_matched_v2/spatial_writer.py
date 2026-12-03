"""Same fixed-16 writer, with an optional TRAIN-only full-field rank term."""
import spatial_bootstrap
import time
import torch
from torch.nn import functional as F
from common import core, j, a, m
import geometry as geo
import run_coordinate as frozen


class CountedRuntime:
    """Logical forward calls; checkpoint recomputation is not a distinct logical call."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.counts = dict(encode=0, decode=0, tail=0)
    def __getattr__(self, name): return getattr(self.runtime, name)
    def encode(self, *args): self.counts['encode'] += 1; return self.runtime.encode(*args)
    def decode(self, *args): self.counts['decode'] += 1; return self.runtime.decode(*args)
    def tail(self, *args): self.counts['tail'] += 1; return self.runtime.tail(*args)


def score_margins(scores, legal_count):
    values, indices = scores.topk(2, dim=-1)
    return values[..., 0]-values[..., 1], indices[..., 0] < legal_count


def spatial_loss(field, assets, point, identity, margin=.015, radius=16.):
    # Training assets have 8 independent negative codes. Never accept an EVAL bank.
    if assets.marker_bank.carriers.shape[0] != len(assets.identities)+8:
        raise ValueError('Spatial objective requires the frozen TRAIN negative bank')
    windows = F.unfold(field, kernel_size=24).transpose(1, 2).reshape(-1, 16, 24, 24)
    scores = torch.cat([assets.marker_bank(windows[k:k+64]) for k in range(0, len(windows), 64)])
    fh, fw = field.shape[-2:]; cols = fw-23
    offsets = torch.arange(len(windows), device=field.device)
    points = torch.stack(((offsets % cols+12)*8, (offsets//cols+12)*8), 1)
    outside = (points-torch.as_tensor(point,device=field.device,dtype=field.dtype)).square().sum(1) > radius**2
    margins, legal = score_margins(scores, len(assets.identities))
    # Same top1-minus-top2 margin and legitimate-winner eligibility as the scanner.
    eligible = outside & legal & (margins > 0)
    false_margins = torch.where(eligible, margins, torch.zeros_like(margins))
    highest_false = false_margins.max()
    local = assets.scores(field, point, assets.marker_bank)
    other = torch.cat((local[:identity], local[identity+1:]))
    target_margin = local[identity]-other.max()
    loss = F.relu(margin+highest_false-target_margin)
    return loss, {'target_identity_score': float(local[identity].detach()),
        'target_margin': float(target_margin.detach()), 'highest_false_margin': float(highest_false.detach()),
        'eligible_false_windows': int(eligible.sum()), 'spatial_loss': float(loss.detach())}


def loss_update(rt, cache, param, assets, assignment, objective, cfg):
    if objective not in ('local', 'spatial'): raise ValueError(objective)
    z = cache['z18'].to(rt.device).to(rt.dtype)
    site = geo.SITES[assignment['site']]
    channel = assignment['channel'] if assets.variant == 'ABC' else 0
    idx = assets.identity_index(assignment['site'], assignment['channel'])
    margin = cfg['identity_margin']
    views = {'marker_only': [('marker', (channel,))],
        'reference_only': [('reference', ()), ('reference', (10, -10))],
        'content_only': [('content', ()), ('content', (10, -10))],
        'combined': [('both', ()), ('both', (10, -10)), ('marker', (channel,)),
                     ('wrong_reference', (10,)), ('wrong_reference', (-10,))]}
    logs = {}; spatial_logs = []
    for arm, targets in views.items():
        fields, _ = frozen.make_fields(param, z, assets, assignment)
        rgb = core.quantize_ste(rt.decode(rt.tail(fields[arm], cache)))
        leaf = rgb.detach().requires_grad_(True)
        for number, (target, angles) in enumerate(targets):
            view = j.view_rgb(leaf, angles); field = rt.encode(view); loss = leaf.sum()*0
            if target == 'marker':
                point = geo.move(site, sum(angles))
                scores = assets.scores(field, point, assets.marker_bank)
                loss = loss+j.rank_loss(scores, idx, margin)
                if objective == 'spatial':
                    extra, details = spatial_loss(field, assets, point, idx, cfg['spatial_margin'], cfg['negative_exclusion_radius_px'])
                    loss = loss+cfg['spatial_weight']*extra
                    spatial_logs.append({'arm': arm, **details})
            if target in ('reference', 'both'):
                loss = loss+j.rank_loss(assets.scores(field, geo.ORIGIN, assets.reference_bank), 0, margin)
            if target in ('content', 'both'):
                loss = loss+j.rank_loss(assets.scores(field, geo.ORIGIN, assets.content_bank), 0, margin)
            if target == 'wrong_reference':
                scores = assets.scores(field, geo.ORIGIN, assets.reference_bank)
                loss = loss+F.relu(margin+scores[0]-scores[1:].max())
            if arm in ('marker_only', 'reference_only'):
                loss = loss+F.relu(assets.scores(field, geo.ORIGIN, assets.content_bank)[0])
            if not torch.isfinite(loss): raise ValueError('Nonfinite objective')
            logs[f'{arm}/{number}/{target}'] = float(loss.detach()); (loss/10).backward()
            del loss, field, view
        if leaf.grad is None or not torch.isfinite(leaf.grad).all(): raise ValueError('Invalid RGB gradient')
        rgb.backward(leaf.grad); del rgb, leaf, fields
    if param.grad is None or not torch.isfinite(param.grad).all(): raise ValueError('Invalid parameter gradient')
    return {'local_view_losses': logs, 'spatial_terms': spatial_logs,
            'logical_leaf_backward_calls': 10, 'logical_tail_backward_calls': 4}


def optimize(runtime, cache, assets, assignment, objective, cfg, dest):
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint, ledger = dest/'checkpoint.pt', dest/'attempts.json'
    param = torch.nn.Parameter(frozen.initialization(assets, assignment))
    optimizer = torch.optim.Adam([param], lr=cfg['learning_rate']); done=[]; logs=[]; costs=[]
    if checkpoint.exists():
        state=m.load_tensor(checkpoint); param.data.copy_(state['parameters'].to(runtime.device))
        optimizer.load_state_dict(state['optimizer']); done,logs,costs=state['completed'],state['logs'],state['costs']
    reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
    if done!=list(range(len(done))) or reserved!=len(done):
        raise ValueError('Interrupted reserved update retained; no hidden replacement beyond 16')
    meter=CountedRuntime(runtime); start=time.perf_counter()
    old=a.read(dest/'optimization.json') if (dest/'optimization.json').exists() else {}
    if torch.cuda.is_available(): torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    try:
        while len(done)<16:
            step=m.reserve(ledger,16)
            if step is None: break
            before=dict(meter.counts); tick=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            detail=loss_update(meter,cache,param,assets,assignment,objective,cfg)
            optimizer.step()
            if not torch.isfinite(param).all(): raise ValueError('Nonfinite parameter')
            if torch.cuda.is_available(): torch.cuda.synchronize()
            step_cost={k:meter.counts[k]-before[k] for k in before}
            step_cost.update(seconds=time.perf_counter()-tick, leaf_backward_calls=10, tail_backward_calls=4)
            done.append(step); logs.append(detail); costs.append(step_cost)
            m.save_tensor(checkpoint,{'parameters':param.detach().cpu(),'optimizer':optimizer.state_dict(),
                'completed':done,'logs':logs,'costs':costs})
            a.atomic_json(dest/'optimization_log.json', {'updates':logs,'costs':costs})
            print('Optimize',assets.variant,objective,assignment['source'],step+1,'/16',flush=True)
    finally:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        a.atomic_json(dest/'optimization.json',{'completed_updates':len(done),'reserved_updates':a.read(ledger)['reserved'] if ledger.exists() else 0,
            'planned_updates':16,'cumulative_seconds':old.get('cumulative_seconds',0)+time.perf_counter()-start,
            'logical_forward_calls_committed':{k:sum(c[k] for c in costs) for k in ('encode','decode','tail')},
            'logical_backward_calls_committed':{'rgb_leaf':10*len(done),'sampling_tail':4*len(done)},
            'calls_this_attempt_including_uncommitted':meter.counts,
            'peak_allocated_bytes':max(old.get('peak_allocated_bytes',0),torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0),
            'peak_reserved_bytes':max(old.get('peak_reserved_bytes',0),torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0),
            'spatial_score_map_calls_committed':2*len(done) if objective=='spatial' else 0,
            'cost_scope':'logical calls; autograd checkpoint recomputation included in wall time and peak memory, not separately counted',
            'initialization':'same frozen public carriers, no old optimized checkpoint','selection':'last committed step only'})
    if done!=list(range(16)): raise ValueError('Incomplete writer')
    return param.detach()
