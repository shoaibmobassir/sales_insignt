"""
Notebook Executor Module

Executes Jupyter notebooks programmatically and saves outputs.
"""

import sys
import json
from pathlib import Path
from typing import List, Optional
import subprocess
import nbformat
from nbconvert import PythonExporter
from nbconvert.preprocessors import ExecutePreprocessor
import warnings
warnings.filterwarnings('ignore')


def execute_notebook(notebook_path: Path, timeout: int = 600) -> bool:
    """
    Execute a Jupyter notebook and save the executed version.
    
    Parameters:
    -----------
    notebook_path : Path
        Path to the notebook file
    timeout : int
        Timeout in seconds for execution
        
    Returns:
    --------
    bool
        True if execution succeeded, False otherwise
    """
    if not notebook_path.exists():
        print(f"  ⚠ Notebook not found: {notebook_path}")
        return False
    
    print(f"  Executing {notebook_path.name}...")
    
    try:
        # Read notebook
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)
        
        # Execute notebook
        ep = ExecutePreprocessor(timeout=timeout, kernel_name='python3')
        ep.preprocess(nb, {'metadata': {'path': notebook_path.parent}})
        
        # Save executed notebook
        output_path = notebook_path.parent / f"{notebook_path.stem}_executed.ipynb"
        with open(output_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        
        print(f"  ✓ Successfully executed {notebook_path.name}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error executing {notebook_path.name}: {e}")
        return False


def execute_notebooks(notebooks_dir: Path, pattern: Optional[str] = "*.ipynb") -> List[bool]:
    """
    Execute all notebooks matching a pattern.
    
    Parameters:
    -----------
    notebooks_dir : Path
        Directory containing notebooks
    pattern : str, optional
        Glob pattern for notebook files (default: "*.ipynb")
        
    Returns:
    --------
    List[bool]
        List of success status for each notebook
    """
    notebook_files = list(notebooks_dir.glob(pattern))
    
    if not notebook_files:
        print(f"  No notebooks found in {notebooks_dir}")
        return []
    
    results = []
    for notebook_path in sorted(notebook_files):
        # Skip already executed notebooks
        if '_executed' in notebook_path.name:
            continue
        result = execute_notebook(notebook_path)
        results.append(result)
    
    return results


def convert_notebook_to_script(notebook_path: Path, output_path: Optional[Path] = None) -> bool:
    """
    Convert a notebook to a Python script.
    
    Parameters:
    -----------
    notebook_path : Path
        Path to the notebook file
    output_path : Path, optional
        Output path for the script (default: same name with .py extension)
        
    Returns:
    --------
    bool
        True if conversion succeeded, False otherwise
    """
    if not notebook_path.exists():
        print(f"  ⚠ Notebook not found: {notebook_path}")
        return False
    
    if output_path is None:
        output_path = notebook_path.parent / f"{notebook_path.stem}.py"
    
    try:
        # Read notebook
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)
        
        # Convert to Python
        exporter = PythonExporter()
        (body, resources) = exporter.from_notebook_node(nb)
        
        # Save script
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(body)
        
        print(f"  ✓ Converted {notebook_path.name} to {output_path.name}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error converting {notebook_path.name}: {e}")
        return False
