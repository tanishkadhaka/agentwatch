FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# create demo data on first start if no database exists, then launch the dashboard
CMD ["sh", "-c", "[ -f agentwatch.db ] || (python scripts/generate_traffic.py && python scripts/run_redteam.py); streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0"]
EXPOSE 8501
