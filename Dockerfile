ARG PYTHON_VERSION=3.12
FROM rust:1-trixie AS rust
RUN rustup component add clippy rustfmt

FROM python:${PYTHON_VERSION}-slim-trixie AS base
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /src
COPY pyproject.toml .
RUN python -m venv /venv && python -c "import tomllib; b = tomllib.load(open('pyproject.toml', 'rb')); p = b['project']; \
print(*b['build-system']['requires'], *p['dependencies'], *(r for extra in p['optional-dependencies'].values() for r in extra if not r.startswith(p['name'] + '[')), sep='\\n')" > /requirements.txt \
    && /venv/bin/pip install --no-cache-dir -r /requirements.txt
ENV PATH="/venv/bin:${PATH}"

FROM base AS build
COPY --from=rust /usr/local/cargo/bin /usr/local/cargo/bin
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH="/usr/local/cargo/bin:${PATH}"
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev git && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && touch src/lib.rs && cargo fetch --locked
COPY deity_informant_analysis deity_informant_analysis
COPY src src
COPY tools tools
COPY tests tests
COPY docs docs
COPY README.md NOTICE LICENSE ./
RUN cargo fmt --all --check && cargo clippy --all-targets --features python --locked -- -D warnings \
    && cargo test --locked --features nmos && maturin build --locked --out /dist -i python \
    && maturin sdist --out /dist
FROM python:${PYTHON_VERSION}-slim-trixie AS bare
WORKDIR /src
COPY --from=build /dist /dist
COPY pyproject.toml tools/bare_imports.py ./
RUN pip install --no-cache-dir /dist/*.whl && pip check && python bare_imports.py > /bare.txt

FROM base AS test
COPY --from=build /dist /dist
COPY --from=bare /bare.txt /bare.txt
RUN pip install --no-index --no-deps /dist/*.whl
COPY deity_informant_analysis deity_informant_analysis
RUN cp /venv/lib/python*/site-packages/deity_informant_analysis/_native*.so deity_informant_analysis/
COPY tools tools
COPY tests tests
WORKDIR /checks
COPY tools tools
COPY tests tests
COPY pyproject.toml .
CMD ["pytest", "tests/", "-n", "auto", "--dist=worksteal", "--cov=deity_informant_analysis", "--cov-fail-under=86"]
