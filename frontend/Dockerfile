FROM python:3.12-slim

# The page is static files served by Python's own web server, so nothing is installed.
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app
WORKDIR /app
ENV PYTHONUNBUFFERED=1
USER app
COPY --chown=app:app serve.py .
COPY --chown=app:app site ./site

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/', timeout=4)"
CMD ["python", "serve.py"]
