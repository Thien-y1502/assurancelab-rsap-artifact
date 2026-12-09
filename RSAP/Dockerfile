FROM python:3.12-slim
WORKDIR /opt/assurancelab
COPY src ./src
COPY common.py ./common.py
COPY RSAP ./RSAP
ENV PYTHONPATH=/opt/assurancelab/src:/opt/assurancelab
CMD ["python", "RSAP/run_rsap_v2.py"]
