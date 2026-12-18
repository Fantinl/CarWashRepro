FROM python:3.12.3-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LANG=C.UTF-8
WORKDIR /app
COPY original/results_rejudge_v1.json original/results_rejudge_v2.json original/
COPY scripts/ scripts/
COPY repro/ repro/
CMD ["bash"]
