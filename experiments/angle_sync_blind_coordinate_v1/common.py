import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('coordinate_frozen_readback',HERE/'run_fine.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
a,b,m,core,loop,j=f.a,f.b,f.m,f.core,f.loop,f.s.j
