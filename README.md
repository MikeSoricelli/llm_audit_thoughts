# llm_audit_thoughts

Notes, experiments, and working thoughts on auditing large language models.

> Status: early. The structure below is a starting point and will change as the project takes shape.

## What this is

A place to collect ideas and small experiments about how to audit LLM behavior: what to test, how to measure it, and how much to trust the results.

## Scope

- **Questions** worth asking when auditing a model (behavior, bias, robustness, honesty)
- **Methods** for probing models and interpreting results
- **Notes** on papers, tools, and lessons learned
- **Experiments** that back up claims with data

## Layout

```
.
├── README.md
├── .gitignore
└── ...        # notes and experiments will be added here
```

## Getting started

```bash
git clone https://github.com/MikeSoricelli/llm_audit_thoughts.git
cd llm_audit_thoughts
```

Experiments that call model APIs read credentials from environment variables. Put them in a local `.env` file, which is git-ignored. Never commit keys.

## Contributing

This is a personal notebook, but issues and suggestions are welcome.
