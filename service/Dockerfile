FROM python:3.13-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Only the RNNoise library is used (see voice_gate.py), so its Python dependencies are left out.
RUN pip install --no-cache-dir --no-deps pyrnnoise==0.4.6

# Models change less often than code, so they come first and stay cached.
COPY models/ models/
COPY get_models.py vad_runtime.py diarize_runtime.py voice_gate.py ./
ARG SPEAKER_MODEL_URL
RUN python get_models.py "$SPEAKER_MODEL_URL"

COPY . .
RUN useradd --create-home app && chmod -R a+rX .
USER app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
