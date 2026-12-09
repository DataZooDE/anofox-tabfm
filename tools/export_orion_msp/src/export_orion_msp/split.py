"""MSP uses the same support/query boundary as BiX; row attention stays row-local."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'export_orion_bix' / 'src'))
from export_orion_bix.split import export_pair
