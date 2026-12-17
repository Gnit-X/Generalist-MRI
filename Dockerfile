FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /opt/sandbox
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Controller, provider, evaluation and test fixtures deliberately excluded.
COPY generalist_mri/__init__.py generalist_mri/imaging.py generalist_mri/worker.py ./generalist_mri/
ENV PYTHONPATH=/opt/sandbox
WORKDIR /workspace
