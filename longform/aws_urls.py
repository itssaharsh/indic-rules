# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3"]
# ///
"""Upload the scripts to the private bucket and print the start-up script: two-day signed links, then aws_job.sh.
The training file is signed as in/train.jsonl but not uploaded here: the machine waits for it, so it can start first.
The printed script carries signed links, so it goes to a scratch file, never to git.
    uv run longform/aws_urls.py <bucket> aws_job.sh > <scratch>/userdata-v4.sh        # the training machine
    uv run longform/aws_urls.py <bucket> aws_job_b.sh > <scratch>/userdata-v4b.sh     # the optional second scorer
    aws s3 cp train-v4-full-verified.jsonl s3://<bucket>/in/train.jsonl     # when the rows are ready
"""
import os, sys

import boto3
from botocore.config import Config

BUCKET, BODY = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
s3 = boto3.Session(profile_name="firstcommit", region_name="ap-south-1").client(  # regional endpoint: no redirect for curl
    "s3", endpoint_url="https://s3.ap-south-1.amazonaws.com", config=Config(signature_version="s3v4"))
inputs = {"TRAINER": f"{HERE}/../eval/plain_lora.py", "WRAPPER": f"{HERE}/train_aws.py",
          "SCORE": f"{HERE}/../eval/baseline_indicifeval.py"}
outputs = {"TRAINLOG": "train.log", "ADAPTER": "adapter.tar.gz", "GROUND": "v4-ground.tar.gz", "TRANS": "v4-trans.tar.gz",
           "HI": "v4-ifevalhi.tar.gz", "HIBASE": "base-ifevalhi-penalty.tar.gz", "LOG": "run.log", "LOGB": "run-b.log",
           "CLAIMG": "v4-ground.claim", "CLAIMT": "v4-trans.claim", "CLAIMH": "v4-ifevalhi.claim"}
sign = lambda op, key: s3.generate_presigned_url(op, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=172800)
lines = ["#!/bin/bash"]
for name, path in inputs.items():
    s3.upload_file(path, BUCKET, f"in/{os.path.basename(path)}")
    lines.append(f"GET_{name}='{sign('get_object', 'in/' + os.path.basename(path))}'")
lines.append(f"GET_ROWS='{sign('get_object', 'in/train.jsonl')}'")
lines += [f"GET_{name}='{sign('get_object', 'out/' + outputs[name])}'" for name in ("ADAPTER", "CLAIMG", "CLAIMT", "CLAIMH")]
lines += [f"PUT_{name}='{sign('put_object', 'out/' + key)}'" for name, key in outputs.items()]
print("\n".join(lines))
print(open(f"{HERE}/{BODY}").read())
