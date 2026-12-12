# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3"]
# ///
"""Upload the version 4 inputs to the private bucket and print the start-up script: two-day signed links, then aws_job.sh.
The printed script carries signed links, so it goes to a scratch file, never to git.
    uv run longform/aws_urls.py <bucket> <train-v4-full-verified.jsonl> > <scratch>/userdata-v4.sh
"""
import os, sys

import boto3

BUCKET, ROWS = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
s3 = boto3.Session(profile_name="firstcommit", region_name="ap-south-1").client("s3")
inputs = {"TRAINER": f"{HERE}/../eval/plain_lora.py", "WRAPPER": f"{HERE}/train_aws.py",
          "SCORE": f"{HERE}/../eval/baseline_indicifeval.py", "ROWS": ROWS}
outputs = {"TRAINLOG": "train.log", "ADAPTER": "adapter.tar.gz", "GROUND": "v4-ground.tar.gz", "TRANS": "v4-trans.tar.gz",
           "HI": "v4-ifevalhi.tar.gz", "HIBASE": "base-ifevalhi-penalty.tar.gz", "LOG": "run.log"}
sign = lambda op, key: s3.generate_presigned_url(op, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=172800)
lines = ["#!/bin/bash"]
for name, path in inputs.items():
    s3.upload_file(path, BUCKET, f"in/{os.path.basename(path)}")
    lines.append(f"GET_{name}='{sign('get_object', 'in/' + os.path.basename(path))}'")
lines += [f"PUT_{name}='{sign('put_object', 'out/' + key)}'" for name, key in outputs.items()]
print("\n".join(lines))
print(open(f"{HERE}/aws_job.sh").read())
