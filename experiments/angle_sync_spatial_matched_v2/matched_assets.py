"""Four distinguishable codes shared across routes, never duplicate carriers."""
import spatial_bootstrap
from assets import Assets as OriginalAssets, MASTER, WRONG_MASTER


class Assets(OriginalAssets):
    def __init__(self, device, variant, master=MASTER, training=False):
        if variant not in ('ABC', 'AB_reference'): raise ValueError(variant)
        # ABC keeps the original C meanings and carriers. In the upright control,
        # these same four code labels are identifiers, not estimates of rotation.
        super().__init__(device, 'ABC', master, training)
        self.variant = variant
        self.scan_angles = (0,) if variant == 'ABC' else (-10, 0, 10)

    def identity_index(self, site, channel):
        return self.identities.index({'site': site, 'channel': channel})


def annotate_selected_identity(result):
    """Expose the reference-selected code index; no truth or content selection."""
    if result.get('pose') is None: return
    eligible = [r for r in result['refinements'] if r['status'] == 'unique']
    best = max(r['reference']['margin'] for r in eligible)
    selected = [r for r in eligible if r['reference']['margin'] == best]
    if len(selected) != 1: raise ValueError('Selected pose without unique reference winner')
    result['pose']['marker_index'] = selected[0]['proposal']['marker_index']
    result['pose']['code_label'] = selected[0]['proposal']['code_label']
