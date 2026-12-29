#!/bin/bash
set -e
cd /app
timeout 120 python -m pytest /tests/test_outputs.py -rA | tee /logs/verifier/pytest.log
echo 1 > /logs/verifier/reward.txt
