FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agentpass agentpass
COPY relay relay
RUN useradd -m app && mkdir -p /app/.agentpass && chown app /app/.agentpass
USER app
ENV PORT=7860
# The host's proxy sets the visitor's address. It can be forged, so RELAY_RUNS_PER_DAY is the limit that holds.
CMD ["sh", "-c", "exec uvicorn relay.web:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips '*'"]
