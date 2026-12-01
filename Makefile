.PHONY: test secrets audit sandbox split
test: ; PYTHONPATH=src pytest -q
secrets: ; pre-commit run --all-files detect-secrets gitleaks && gitleaks detect --log-opts="--all" --redact
audit: ; pip-audit -r requirements.txt && (cd extension && npm audit --omit=dev)
sandbox: ; docker build -f docker/sandbox.Dockerfile -t codelens-sandbox:latest .
