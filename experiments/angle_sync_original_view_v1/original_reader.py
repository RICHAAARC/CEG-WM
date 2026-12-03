"""RGB/key/public-assets only: original-view spatial acquisition, no angle enumeration."""
import original_bootstrap
import time
import numpy as np
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from readers import suppress, synchronize
from phase_reader import PHASES


class OriginalViewScanner:
    def __init__(self, runtime, assets):
        if assets.variant != 'ABC':
            raise ValueError('This experiment freezes the ABC identity bank')
        self.rt, self.assets = runtime, assets

    @torch.no_grad()
    def scan(self, rgb):
        synchronize(); started = time.perf_counter()
        h, w = rgb.shape[-2:]
        padded = F.pad(rgb, (32, 32, 32, 32), value=128/255)
        # Keep the prior zero-view interpolation convention exactly; never enumerate angles.
        view = geo.rotate_canvas(padded, 0)
        points = geo.grid(*padded.shape[-2:], padded.device)
        candidates, counts, lattices = [], [], {}
        nvalid = len(self.assets.identities)
        for pi, (dx, dy) in enumerate(PHASES):
            shifted = view if dx == dy == 0 else geo.sample(view, points + view.new_tensor((dx, dy)))
            field = self.rt.encode(core.quantize_ste(shifted))
            fh, fw = field.shape[-2:]; cols = fw - 23
            windows = F.unfold(field, kernel_size=24).transpose(1, 2).reshape(-1, 16, 24, 24)
            scores = torch.cat([self.assets.marker_bank(windows[k:k+64]) for k in range(0, len(windows), 64)])
            if not torch.isfinite(scores).all():
                raise ValueError('Nonfinite marker scores; condition retained as failed')
            lattices[f'scores_{pi:02d}'] = scores.cpu().numpy()
            lattices[f'shape_{pi:02d}'] = np.asarray([fh-23, cols], dtype=np.int32)
            values, indices = scores.topk(2, dim=1)
            margins = values[:, 0] - values[:, 1]
            offsets = ((indices[:, 0] < nvalid) & (margins > 0)).nonzero().flatten()
            records = torch.stack((offsets, indices[offsets, 0], margins[offsets]), 1).cpu().tolist()
            count = 0
            for offset, index, margin in records:
                offset, index = int(offset), int(index)
                point = [(offset % cols + 12)*8 + dx - 32, (offset // cols + 12)*8 + dy - 32]
                if not (0 <= point[0] < w and 0 <= point[1] < h):
                    continue
                identity = self.assets.identities[index]
                candidates.append({'site': identity['site'], 'channel': identity['channel'],
                    'marker_index': index, 'observed_point': point, 'coarse_angle': identity['channel'],
                    'scan_view_angle': 0, 'marker_margin': margin, 'sampling_phase': [dx, dy]})
                count += 1
            counts.append({'view_angle': 0, 'phase': [dx, dy], 'valid_candidates': count})
            del scores, windows, field
        candidates.sort(key=lambda c: -c['marker_margin'])
        proposals = suppress(candidates, 2)
        synchronize()
        return {'proposals': proposals, 'raw_candidate_count': len(candidates),
            'all_candidates': candidates, 'phase_counts': counts,
            'cost': {'vae_encodes': 16, 'seconds': time.perf_counter()-started},
            'scope': 'original observed view; all 16 public spatial phases; no truth'}, lattices


def audit_acquisition(scan, lattices, assignment, pose, identities):
    """Evaluation AFTER blind acquisition. Never returned to the scanner/refiner."""
    import math
    truth = geo.move(geo.SITES[assignment['site']], pose['angle'], (-pose['crop'][0], -pose['crop'][1]))
    idx = identities.index({'site': assignment['site'], 'channel': assignment['channel']})
    def correct(c):
        return (c['site'] == assignment['site'] and c['channel'] == assignment['channel']
                and abs(c['coarse_angle'] - pose['angle']) <= 2
                and math.dist(c['observed_point'], truth) <= 16)
    raw_rank = next((i+1 for i, c in enumerate(scan['all_candidates']) if correct(c)), None)
    nms_rank = next((i+1 for i, c in enumerate(suppress(scan['all_candidates'])) if correct(c)), None)
    local = []
    for pi, (dx, dy) in enumerate(PHASES):
        rows, cols = map(int, lattices[f'shape_{pi:02d}'])
        col = int(round((truth[0]-dx+32)/8-12)); row = int(round((truth[1]-dy+32)/8-12))
        if not (0 <= col < cols and 0 <= row < rows):
            local.append({'phase': [dx, dy], 'status': 'outside_lattice'}); continue
        values = lattices[f'scores_{pi:02d}'][row*cols+col]
        target = float(values[idx]); others = np.delete(values, idx)
        local.append({'phase': [dx, dy], 'status': 'completed',
            'observed_point': [(col+12)*8+dx-32, (row+12)*8+dy-32],
            'identity_rank': 1+int(np.sum(others >= target)), 'identity_margin': target-float(others.max())})
    return {'exact_cancellation': pose['angle'] == assignment['channel'],
        'top1_pose_coverage': bool(scan['proposals'] and correct(scan['proposals'][0])),
        'top2_pose_coverage': any(correct(c) for c in scan['proposals']),
        'first_correct_raw_rank': raw_rank, 'first_correct_nms_rank': nms_rank,
        'truth_marker': truth, 'nearest_lattice_diagnostics': local,
        'scope': 'truth-only audit after frozen blind proposals; never used for selection'}
