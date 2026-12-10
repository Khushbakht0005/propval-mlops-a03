# Astro Runtime image for the local Airflow stack (Milestone 1).
#
# The repository-root Dockerfile is reserved for the FastAPI backend
# (Milestone 2/3), so the Airflow image is built from this folder and passed to
# the Astro CLI explicitly:
#
#   docker build -t propval-airflow:1.0.0 airflow/
#   astro dev start --image-name propval-airflow:1.0.0
#
# Pinned Astro Runtime (Airflow 3) — never "latest".
FROM astrocrpublic.azurecr.io/runtime:3.4-1

COPY requirements.txt /tmp/propval-airflow-requirements.txt
RUN pip install --no-cache-dir -r /tmp/propval-airflow-requirements.txt
