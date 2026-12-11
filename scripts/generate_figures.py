"""Run the final data-derived figure scripts. Figure 1 is supplied artwork."""
from pathlib import Path
import subprocess,sys
for n in (3,4,5):
    subprocess.run([sys.executable,str(Path(__file__).with_name(f'generate_figure{n}_final.py'))],check=True)
