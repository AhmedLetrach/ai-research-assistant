# Security policy

This is an experimental local research application, not a production service. Do not expose it to untrusted users or process confidential data.

## Known findings

The December 2026 installed-environment pip-audit reported ChromaDB 1.5.9 advisories PYSEC-2026-311 (listed twice), PYSEC-2026-3813, PYSEC-2026-3814 and PYSEC-2026-3815. No fix versions were reported. CrewAI requires ChromaDB; the project's PDF retrieval uses FAISS and Rust BM25. Vulnerability reachability has not been established. The local research-engine package was skipped by pip-audit; its Cargo.lock was checked separately using cargo audit, with no reported findings.

Bandit reported no findings in the scanned application source. The audits are snapshots, not guarantees. Development dependencies added after the audit should be checked again.

## Reporting

Please use GitHub private vulnerability reporting if enabled on the repository. Avoid posting exploit details, credentials or private documents in public issues. No response-time or maintenance guarantees are provided.

## Safe use

Keep API keys in the ignored .env file. Use trusted PDFs and locally generated indexes only. Remote model calls and academic search can disclose prompts, selected passages and eligible history. Telemetry suppression is configured for the CrewAI workflow but has not been independently verified. Do not assume complete network isolation.
