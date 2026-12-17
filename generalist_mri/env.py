"""Minimal non-executing .env reader. Never source a configuration as shell code."""
from pathlib import Path
import os
import re
import shlex


def load_env(path=".env"):
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for number,line in enumerate(path.read_text().splitlines(),1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key,sep,value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",key):
            raise ValueError(f"Invalid .env syntax at line {number}")
        lex = shlex.shlex(value,posix=True); lex.whitespace_split=True; lex.commenters="#"
        values = list(lex)
        if len(values)>1:
            raise ValueError(f"Quote whitespace in .env value at line {number}")
        os.environ.setdefault(key,values[0] if values else "")
        loaded.append(key)
    return loaded


def load_controller_env(path=None):
    """Load the selected controller configuration without requiring credentials.

    Offline operations can use process-environment redaction even if this file
    is unavailable. Check access before opening it; report only non-secret state.
    The strict, non-executing parser remains available through ``load_env``.
    """
    if path is None:
        override = 'GENERALIST_MRI_ENV_FILE' in os.environ
        path = os.environ.get('GENERALIST_MRI_ENV_FILE', Path(__file__).resolve().parent.parent/'.env')
        source = 'override' if override else 'project_default'
    else:
        source = 'explicit'
    selected = Path(path)
    report = {'status':'missing','source':source,'loaded_variables':0}
    try:
        if not selected.is_file():
            return report
        if not os.access(selected, os.R_OK):
            return dict(report,status='unreadable')
        loaded = load_env(selected)
    except OSError:
        return dict(report,status='unreadable')
    except ValueError:
        # Parsing can fail after earlier entries were applied; do not invent a
        # count or include the malformed line/value in public records.
        return dict(report,status='invalid',loaded_variables=None)
    return dict(report,status='loaded',loaded_variables=len(loaded))
