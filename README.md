# autoresearch-cloud

Run [autoresearch](https://github.com/karpathy/autoresearch) experiment loops on cloud GPUs via [Modal](https://modal.com).

## Prerequisites

1. **Modal account** — [sign up](https://modal.com) (free tier available, pay-per-second for GPUs)
2. **A coding agent CLI** — one of:
   - [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (recommended)
   - [Codex](https://github.com/openai/codex)

## Setup

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/har1kaush1k/autoresearch-cloud.git
cd autoresearch-cloud
uv sync

# Authenticate with Modal (one-time)
uv run modal setup
```

### Agent authentication

You have two options for authenticating your agent CLI:

**Option A: Subscription login (no API key needed)**
```bash
claude          # logs in via browser, uses your Pro/Max subscription
# or: codex    # logs in via browser, uses your Plus/Pro subscription
```

**Option B: API key**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or: export OPENAI_API_KEY=sk-...
```

Both work. Use whichever fits your setup.

## Status

Early development — see [WORKLOG.md](WORKLOG.md) for progress.
