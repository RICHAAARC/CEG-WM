from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
if not (HERE/'common.py').exists():sys.path.insert(0,str(HERE.parent/'angle_sync_blind_coordinate_v1'))
