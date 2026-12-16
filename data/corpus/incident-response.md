# Incident Response Runbook

## Severity levels

- **SEV1**: a customer-facing outage or data loss. The on-call engineer must acknowledge
  the page within 5 minutes.
- **SEV2**: a degraded service with a workaround. Acknowledge within 30 minutes.
- **SEV3**: a minor issue with no customer impact. Handle during business hours.

## During a SEV1

The incident commander posts the first status page update within 15 minutes of
acknowledging the page, then every 30 minutes until resolution.

## After the incident

A blameless postmortem is written for every SEV1 and SEV2 incident and published within
5 business days. Action items get an owner and a due date.
