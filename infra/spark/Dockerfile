FROM apache/spark:3.5.3

USER root

RUN pip install --no-cache-dir --no-deps delta-spark==3.2.0 && \
    pip install --no-cache-dir \
    importlib-metadata>=6.0.0 \
    pyyaml==6.0.2 \
    python-dotenv==1.0.1 \
    vaderSentiment==3.3.2 \
    pandas==2.0.3 \
    numpy==1.24.4 \
    scipy==1.10.1 \
    psycopg2-binary==2.9.9 && \
    mkdir -p /home/spark/.ivy2 /opt/spark/work-dir && \
    chown -R 185:185 /home/spark /opt/spark/work-dir

USER 185
WORKDIR /opt/spark/work-dir
ENV HOME=/home/spark
ENV PYTHONPATH=/opt/spark/work-dir
