# Deploying the public demo

One EC2 instance runs the whole Docker Compose stack behind Caddy. The model is trained on your machine and copied over, because a 2 GB server cannot train on 500,000 rows. In a local rehearsal the containers used about 800 MB in total.

## Cost

List prices for us-east-1, read from the AWS price list on 21 December 2026, for a 730-hour month:

| Resource | Price | Per month |
|---|---|---:|
| t4g.small (2 vCPU, 2 GB) | $0.0168/hour | $12.26 |
| Public IPv4 address | $0.005/hour | $3.65 |
| 20 GB gp3 disk | $0.08/GB-month | $1.60 |
| **Total** | | **$17.51** |

Outbound traffic beyond the AWS free allowance is extra. What you actually pay depends on your account:

- Accounts opened after 15 July 2025 get credits ($100 at sign-up, up to $100 more), which cover these charges until they run out or the free plan ends after 6 months.
- The separate t4g.small free trial ends on 31 December 2026.

The instance uses standard CPU credits, so a traffic spike slows it down and does not add a charge.

## Deploy

```bash
brew install awscli && aws configure   # use an IAM user, not the root account
docker compose up -d                   # local stack with a trained model
deploy/export_seed.sh                  # packages the database and model registry
deploy/aws/up.sh                       # lists what it will create, waits for you to type "create"
```

`up.sh` prints the public URLs when it finishes.

## Tear down

```bash
deploy/aws/down.sh
```

This terminates the instance with its disk, deletes the security group and key pair, and then lists anything still tagged `Project=riskstream-demo`.

## What protects it

- Only ports 80 and 443 are public. SSH is open to the IP address you deployed from.
- `/predict` allows 60 requests per minute per IP address and rejects bodies over 16 KB.
- `/admin/*` and MLflow are not routed, and `/admin/*` also needs a token.
- The Postgres password and admin token are generated on the server, in an untracked `.env`.
- The instance has no IAM role, and containers cannot reach the instance metadata service.
