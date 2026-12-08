"""User-configurable data locations; the repository contains no datasets."""
import os
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
def data_path(relative=''):
    return str(Path(os.environ.get('SAM3_SPI_DATA_ROOT',PROJECT_ROOT/'data'))/relative)
def annotation_path(relative=''):
    return str(Path(os.environ.get('SAM3_SPI_ANNOTATION_ROOT',PROJECT_ROOT/'annotations'))/relative)
