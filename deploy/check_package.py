"""Exercise the actual Lambda zip with isolated imports and a v2 HTTP event."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def check(folder):
    sys.path.insert(0, str(folder))
    from fraud.lambda_handler import handler

    sample = (folder / "examples/review.json").read_text()
    event = {
        "version": "2.0",
        "rawPath": "/predict",
        "rawQueryString": "",
        "headers": {
            "content-type": "application/json",
            "host": "demo.lambda-url.ap-south-1.on.aws",
        },
        "requestContext": {
            "http": {
                "method": "POST",
                "path": "/predict",
                "sourceIp": "127.0.0.1",
                "protocol": "HTTP/1.1",
            }
        },
        "isBase64Encoded": False,
        "body": sample,
    }
    response = handler(event, {})
    result = json.loads(response["body"])
    if response["statusCode"] != 200 or result["decision"] != "review":
        raise RuntimeError(response)
    print("Packaged Lambda scored synthetic payment", result)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        check(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as temp:
            with ZipFile(
                Path(__file__).resolve().parents[1] / "dist/function.zip"
            ) as archive:
                archive.extractall(temp)
            subprocess.run([sys.executable, "-I", "-S", __file__, temp], check=True)
