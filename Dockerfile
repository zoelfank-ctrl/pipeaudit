FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIPE_AUDIT_SEED=0

WORKDIR /work

# install dependencies first for better layer caching
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /opt/pipeaudit
RUN pip install --no-cache-dir /opt/pipeaudit

WORKDIR /work
ENTRYPOINT ["pipeaudit"]
CMD ["--help"]
