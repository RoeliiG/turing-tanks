# Everything a live match needs, except for the language models. They are downloaded on the first start.
# docker run --rm -p 127.0.0.1:4177:4177 -v turing-tanks:/models ghcr.io/roeliig/turing-tanks
FROM ollama/ollama:0.40.26 AS ollama
# Every folder in there is for graphics cards, and they are nearly all of its size.
RUN rm -r /usr/lib/ollama/*/

FROM python:3.13-slim
LABEL org.opencontainers.image.source=https://github.com/RoeliiG/turing-tanks
COPY --from=ollama /usr/bin/ollama /usr/bin/
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
ADD https://raw.githubusercontent.com/ollama/ollama/v0.40.26/LICENSE /usr/lib/ollama/

WORKDIR /game
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# File by file, because a working copy also holds things that are nobody's business.
COPY LICENSE *.py *.json *.npz ./
COPY drivers drivers/
COPY docs/index.html docs/*.woff2 docs/OFL.txt docs/

# Numba compiles the rules here, so nobody has to wait for it: for any processor ("generic"), not only for the one that builds this image.
# It compiles again when the time of sim.py has changed, and an image keeps no fractions of a second.
ENV TANKS_HOST=0.0.0.0 OLLAMA_MODELS=/models NUMBA_CPU_NAME=generic
RUN useradd -m tank && mkdir /models && chown tank . /models && touch -d 2026-01-01 sim.py
USER tank
RUN python check.py && python -c "import server; server.warm_up()"

EXPOSE 4177
CMD ["python", "server.py"]
