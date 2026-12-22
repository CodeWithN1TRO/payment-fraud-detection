# AWS deployment and cleanup

**Cost warning.** Creating the stack can incur charges for [Lambda requests and duration](https://aws.amazon.com/lambda/pricing/), [CloudWatch logs](https://aws.amazon.com/cloudwatch/pricing/), [S3 requests and storage](https://aws.amazon.com/s3/pricing/) and applicable data transfer. Check your account credits and regional rates. Set a billing alert before deploying. An alert does not cap spending. Never assume this deployment is free.

The default region is Mumbai (`ap-south-1`). The stack creates a Python 3.12 x86-64 Lambda with 1,024 MB memory, 30-second timeout, a log group with seven-day retention, a role limited to writing that group's log streams, and an **AWS_IAM** Function URL. No provisioned concurrency, API Gateway, NAT gateway, permanent data store or public unauthenticated route is configured. The URL is internet-routable and requires signed requests.

## Local checks without AWS charges

Use the project root, Python 3.12 and an activated virtual environment. The dependency package is built from Linux wheels. Run its isolated import and prediction check on Linux x86-64, including WSL2 on Windows.

```bash
python -m pip install -r deploy/requirements.txt
python deploy/package.py
python deploy/check_package.py
```

The package contains the model, API, dashboard and aggregate results. The script verifies the [250 MB expanded deployment limit](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html). The tested build was about 51.6 MiB compressed and 168.3 MiB expanded. A temporary S3 bucket handles the upload because the archive exceeds the direct upload limit.

## Access

Use temporary credentials through an SSO profile or an authorised role. Never commit tokens, access keys or private configuration. The deployment identity needs access to the demo CloudFormation stack and its Lambda, Function URL, log group and IAM role, including permission to pass the role to Lambda. It also needs to create and remove the temporary staging bucket and put, get and delete its package. Restrict access to this demo's resources.

The verification step uses a same-account identity with both `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` on the demo function. See [AWS access control](https://docs.aws.amazon.com/lambda/latest/dg/urls-auth.html) and [signed invocation](https://docs.aws.amazon.com/lambda/latest/dg/urls-invocation.html). A normal browser request will fail authentication. Use the dashboard locally.

## Create and verify

After selecting the intended profile, check your account. The status command only identifies the current caller. Replace ACCOUNT_ID with that 12-digit account number.

```bash
python deploy/aws.py status
python deploy/aws.py create --account ACCOUNT_ID --accept-charges
python deploy/aws.py verify
```

The create command requests a new stack named `trace-payment-fraud-demo`, waits for completion, removes the temporary package and bucket, then sends a signed synthetic POST to `/predict`. It checks the response and model version. An existing stack is never overwritten. Supply the same `--region` option on every command if using a different region.

## Remove the stack

```bash
python deploy/aws.py delete --account ACCOUNT_ID
```

Deletion checks the account and project tag before removing this stack. Verify that the stack reached DELETE_COMPLETE. If setup was interrupted, check the printed temporary bucket name and the stack's event history. A failed verification can leave the created stack active. Review CloudWatch and billing after cleanup.
