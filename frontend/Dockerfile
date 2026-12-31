FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# run as an unprivileged user
RUN useradd --create-home --uid 1000 app && chown app:app /app
USER app
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app app_pages ./app_pages
COPY --chown=app:app app.py api.py components.py logo.svg ./

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
