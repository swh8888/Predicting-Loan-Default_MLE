# Official Airflow image (Python 3.11). Pinned tag, never 'latest'.
FROM apache/airflow:2.9.3-python3.11

# Install Java for PySpark. Debian Bookworm ships OpenJDK 17, which Spark 3.5 supports.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Install Python dependencies as the airflow user.
USER airflow
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
