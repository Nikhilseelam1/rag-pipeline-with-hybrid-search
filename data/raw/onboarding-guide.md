# New Engineer Onboarding

Welcome to the team. This doc walks through your first week setup.

## Day 1: Accounts and Access

Your manager should have already requested accounts for you, but double
check you have access to:

- GitHub org (`acme-eng`) — you should be added to the `backend` team
- AWS SSO via Okta — request the `developer` role if you don't see it
- PagerDuty — you won't be on call in week one, but you need the account
  set up so you can shadow the on-call engineer
- The internal wiki (Confluence space `ENG`)

## Day 2: Local Environment

Clone the monorepo and run the setup script:

```
git clone git@github.com:acme-eng/monorepo.git
cd monorepo
./scripts/setup.sh
```

The setup script installs the right Node and Python versions via `asdf`,
sets up pre-commit hooks, and seeds a local Postgres database with fixture
data. It takes about 10 minutes on a fresh machine. If it fails on the
Postgres step, it's almost always because Docker Desktop isn't running.

## Day 3–4: First Pull Request

Pick up a ticket labeled `good-first-issue` in the `platform` project.
The PR process is:

1. Branch off `main`, name it `yourname/short-description`
2. Open a draft PR early so people can see direction, not just the diff
3. Request review from your onboarding buddy plus one other engineer
4. CI must pass — unit tests, lint, and the integration suite — before merge
5. Squash-merge once you have two approvals

## Week 1 Check-in

At the end of week one, you'll have a short check-in with your manager to
talk through what's gone well and what's been confusing. This is meant to
be low-pressure — it's normal to still be finding your footing.

## Common Gotchas

New engineers frequently get tripped up by the same few things:

- The local dev server runs on port 4000, not 3000 — the frontend proxy
  assumes this
- `main` is protected; you can't push directly, even for small fixes
- Secrets are pulled from Vault at runtime, so a missing `.env` file won't
  necessarily throw an obvious error — services will just silently use
  defaults for anything not required
