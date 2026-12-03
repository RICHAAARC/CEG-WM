from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
if not (HERE/'common.py').exists():
    sys.path.extend(str(HERE.parent/p) for p in ('angle_sync_blind_coordinate_v1',
        'angle_sync_coordinate_check_v1', 'angle_sync_phase_search_v1', 'angle_sync_original_view_v1'))
