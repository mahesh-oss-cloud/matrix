<!-- Modified for PostTrain Lab. -->
# Security Policy

## Reporting a vulnerability

Report security vulnerabilities privately using the repository's
[private vulnerability reporting](https://github.com/mahesh-oss-cloud/posttrain-lab/security/advisories)
when enabled. If it is unavailable, contact the repository maintainer privately before disclosing
exploit details. Do not open a public issue containing credentials, exploit details or private data.

For a vulnerability specific to upstream Halo, see its
[security policy](https://github.com/whitecircle/halo/security/policy).

## Supported versions

Security fixes for PostTrain Lab target this repository's main branch. Published upstream images
are maintained by their respective publishers.

## Secrets hygiene

Never commit `.env`, `keys/`, private certificates, tokens or passwords. Rotate any exposed
secret immediately; removing it from the visible files is not enough.
