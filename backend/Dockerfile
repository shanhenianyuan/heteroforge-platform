FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HETEROFORGE_DATA_DIR=/var/lib/heteroforge
WORKDIR /app
COPY requirements.txt ./requirements.txt
COPY agent-requirements.txt ./agent-requirements.txt
ARG INSTALL_AGENT_RUNTIME=false
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_AGENT_RUNTIME" = "true" ]; then \
         python -c "import pydantic; major, minor = map(int, pydantic.__version__.split('.')[:2]); assert (major, minor) >= (2, 12) and major < 3, 'DeepSeek Harness SDK requires pydantic>=2.12,<3'" \
         && pip install --no-cache-dir --no-deps -r agent-requirements.txt; \
       fi \
    && useradd --create-home --uid 10001 heteroforge \
    && mkdir -p /var/lib/heteroforge \
    && chown -R heteroforge:heteroforge /var/lib/heteroforge /app
COPY --chown=heteroforge:heteroforge app ./app
USER heteroforge
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
