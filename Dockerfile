# QA Bot GitHub Action - Docker Container
#
# Based on Microsoft's Playwright Python image which includes:
# - Python 3.12 (Ubuntu Noble's python3; the base removes its
#   EXTERNALLY-MANAGED marker, so pip installs system-wide as on jammy)
# - Playwright's browsers (in /ms-playwright) and their OS dependencies
# - Ubuntu Noble base (until 2026-11-25 jammy, whose Python 3.10 reached end
#   of life on 2026-10-01 and which packages had started dropping)
#
# The tag must match the playwright pin in action-constraints.txt: the
# browsers baked into the image belong to that Playwright release, so a
# matching tag makes `playwright install chromium` below a no-op instead of a
# ~300 MB download per build. Bump both together (docs/github-action.md,
# "Action image dependencies").

FROM mcr.microsoft.com/playwright/python:v1.63.0-noble

LABEL org.opencontainers.image.title="QA Bot"
LABEL org.opencontainers.image.description="AI-powered website QA testing: GPT-6 Luna via OpenRouter, or Claude"
LABEL org.opencontainers.image.source="https://github.com/integuide/qa-bot"

WORKDIR /app

# Install additional tools needed for the entrypoint. Listing ca-certificates
# upgrades the base's system CA store (what curl and git trust) to the newest
# noble package on every build, not whatever the base image shipped with.
RUN apt-get update && apt-get install -y \
    ca-certificates \
    git \
    curl \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies: only what the qa_bot
# package imports (requirements.txt), not the web server's or the test
# suite's packages. The image is rebuilt on every run, so the file's ranges
# alone let versions change between two runs of the same code; the
# constraints file pins the exact set the last verified gate ran with (dev
# keeps the ranges).
COPY requirements.txt action-constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c action-constraints.txt

# Install Playwright browsers (Chromium only for CI efficiency). Already
# present when the base tag matches the pinned playwright; this stays as the
# safety net that downloads them if the two ever diverge.
RUN playwright install chromium

# Copy application code (qa_bot package and action files)
COPY qa_bot/ qa_bot/

# Environment variables for CI mode.
# LOG_CHAT_HISTORY must be true for issue screenshots to be persisted (the
# chat logger owns the log directory); LOG_SCREENSHOTS=false keeps noisy
# per-turn screenshots disabled. LOG_DIR points at a container-private path:
# GitHub runs Docker actions with the host-mounted runner workspace as the
# working directory, and chat logs (which can contain page content and typed
# credentials) must never land there. Only the screenshots/ subdirectory is
# exported by entrypoint.sh — chat logs never leave the container.
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV BROWSER_HEADLESS=true
ENV LOG_CHAT_HISTORY=true
ENV LOG_SCREENSHOTS=false
ENV LOG_DIR=/tmp/qa-bot-logs
ENV ENVIRONMENT=ci

# Make entrypoint executable
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
