"""Create one demo stack, verify over signed HTTPS, or remove only that stack."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

ROOT = Path(__file__).resolve().parents[1]
STACK = "trace-payment-fraud-demo"
TAG = {"Key": "TraceProject", "Value": "payment-fraud-detection-v1"}


def create(session, cfn, account):
    package = ROOT / "dist/function.zip"
    if not package.exists():
        raise SystemExit(
            "Run python deploy/package.py and python deploy/check_package.py first."
        )
    s3 = session.client("s3")
    region = session.region_name
    bucket = "trace-staging-" + uuid.uuid4().hex
    key = "function.zip"
    args = {"Bucket": bucket}
    if region != "us-east-1":
        args["CreateBucketConfiguration"] = {"LocationConstraint": region}
    s3.create_bucket(**args)
    print("Temporary staging bucket", bucket, flush=True)
    try:
        with package.open("rb") as handle:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ServerSideEncryption="AES256",
                ExpectedBucketOwner=account,
            )
        result = cfn.create_stack(
            StackName=STACK,
            Tags=[TAG],
            Capabilities=["CAPABILITY_IAM"],
            TemplateBody=(ROOT / "deploy/template.yaml").read_text(),
            Parameters=[
                {"ParameterKey": "Bucket", "ParameterValue": bucket},
                {"ParameterKey": "ObjectKey", "ParameterValue": key},
            ],
            OnFailure="DELETE",
            TimeoutInMinutes=15,
        )
        cfn.get_waiter("stack_create_complete").wait(StackName=result["StackId"])
    finally:
        # Only delete this run's specific key and empty, uniquely named bucket.
        s3.delete_object(Bucket=bucket, Key=key, ExpectedBucketOwner=account)
        s3.delete_bucket(Bucket=bucket, ExpectedBucketOwner=account)


def verify(session, stack):
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack["Outputs"]}
    base = outputs["FunctionUrl"]
    url = urlsplit(base)
    if url.scheme != "https" or not url.hostname.endswith(
        f".lambda-url.{session.region_name}.on.aws"
    ):
        raise ValueError("Unexpected function URL")
    payload = (ROOT / "examples/review.json").read_bytes()
    req = AWSRequest(
        method="POST",
        url=base.rstrip("/") + "/predict",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-Amz-Content-Sha256": hashlib.sha256(payload).hexdigest(),
        },
    )
    SigV4Auth(
        session.get_credentials().get_frozen_credentials(),
        "lambda",
        session.region_name,
    ).add_auth(req)
    with urlopen(
        Request(req.url, data=payload, headers=dict(req.headers)), timeout=45
    ) as response:
        result = json.load(response)
    expected = json.loads((ROOT / "models/manifest.json").read_text())["model_sha256"][
        :12
    ]
    if result.get("version") != expected or result.get("decision") != "review":
        raise RuntimeError("Unexpected deployed prediction")
    print("Verified authenticated endpoint", req.url, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "create", "verify", "delete"])
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument(
        "--account", help="Expected 12-digit AWS account for create and delete"
    )
    parser.add_argument("--accept-charges", action="store_true")
    args = parser.parse_args()
    if args.action == "create" and not args.accept_charges:
        parser.error(
            "Lambda, CloudWatch and S3 may incur charges. Review costs, then use --accept-charges."
        )
    session = boto3.Session(region_name=args.region)
    if session.get_credentials() is None:
        raise SystemExit(
            "No AWS session. Configure a temporary SSO profile, never commit credentials."
        )
    account = session.client("sts").get_caller_identity()["Account"]
    print("AWS account", account, "region", args.region, "stack", STACK)
    if args.action == "status":
        return
    if args.action in ("create", "delete") and args.account != account:
        parser.error(
            "Account mismatch. Confirm the numeric account with the status command."
        )
    cfn = session.client("cloudformation")
    if args.action == "create":
        create(session, cfn, account)
    stack = cfn.describe_stacks(StackName=STACK)["Stacks"][0]
    if TAG not in stack.get("Tags", []):
        raise SystemExit(
            "Refusing to operate on a stack without the expected project tag."
        )
    if args.action == "delete":
        cfn.delete_stack(StackName=stack["StackId"])
        cfn.get_waiter("stack_delete_complete").wait(StackName=stack["StackId"])
        print("Stack removed")
    else:
        verify(session, stack)


if __name__ == "__main__":
    main()
