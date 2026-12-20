# Deployment Guide

This document covers how to deploy the internal API service to staging and production.

## Prerequisites

Before deploying, make sure you have the following installed locally:

- Docker 24+ and docker-compose
- The `deploy-cli` tool, version 2.3 or later (`pip install deploy-cli`)
- Access to the `infra-prod` AWS account (ask in #infra-access on Slack)
- A valid `.env.production` file — copy it from the shared vault, never commit it

## Staging Deployment

Staging deploys automatically on every merge to `main`. If you need to trigger
it manually:

```
deploy-cli push --env staging --service api
```

The staging environment uses the `us-east-1` region and points at the
`api-staging` ECS cluster. Logs are available in CloudWatch under the
`/ecs/api-staging` log group. A staging deploy usually takes 3–4 minutes
to become healthy.

## Production Deployment

Production deploys require a manual approval step. Run:

```
deploy-cli push --env production --service api --require-approval
```

This opens a PR-style approval request in the `#deploys` channel. Once two
engineers approve, the rollout proceeds using a rolling update strategy with
a max unavailable of 1 pod. Rollouts typically take 8–10 minutes for the full
fleet.

### Rollback

If a production deploy causes errors, roll back immediately with:

```
deploy-cli rollback --env production --service api
```

This reverts to the last known-good image tag stored in the deploy history.
Rollbacks are fast — usually under 90 seconds — since they just repoint the
ECS task definition rather than rebuilding anything.

## Configuration Keys

The service reads configuration from environment variables. The most
commonly touched ones during incidents are:

- `MAX_DB_CONNECTIONS` — connection pool size, default 20
- `REQUEST_TIMEOUT_MS` — upstream request timeout, default 5000
- `FEATURE_FLAG_NEW_SEARCH` — toggles the new search backend, default false

Changing these requires a redeploy; they are not hot-reloaded.

## Monitoring

After any deploy, check the `api-health` dashboard in Grafana for error rate
and p99 latency. A healthy deploy should show error rate under 0.5% and p99
latency under 800ms within 5 minutes of rollout completing.
