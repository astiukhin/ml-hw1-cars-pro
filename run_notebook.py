import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).parent
notebook = nbformat.read(root / 'homework.ipynb', as_version=4)
started = time.time()

def progress(cell, cell_index, **kwargs):
    print(f'{time.time() - started:.1f}s | cell {cell_index} | {cell.source.splitlines()[0][:100]}', flush=True)

client = NotebookClient(notebook, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(root)}}, on_cell_start=progress)
try:
    client.execute()
finally:
    nbformat.write(notebook, root / 'homework.ipynb')
print(f'Completed in {time.time() - started:.1f}s', flush=True)
