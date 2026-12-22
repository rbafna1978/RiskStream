#!/usr/bin/env bash
# Remove everything deploy/aws/up.sh created, then list anything still tagged.
set -euo pipefail
export AWS_REGION=${REGION:-us-east-1} AWS_DEFAULT_REGION=${REGION:-us-east-1} AWS_PAGER=""
TAG=riskstream-demo
F="Name=tag:Project,Values=$TAG"

ids=$(aws ec2 describe-instances --filters "$F" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$ids" ]; then
  echo "Terminating $ids (this deletes its disk)"
  # shellcheck disable=SC2086
  aws ec2 terminate-instances --instance-ids $ids >/dev/null
  # shellcheck disable=SC2086
  aws ec2 wait instance-terminated --instance-ids $ids
fi
for sg in $(aws ec2 describe-security-groups --filters "$F" --query 'SecurityGroups[].GroupId' --output text); do
  aws ec2 delete-security-group --group-id "$sg" >/dev/null
done
for key in $(aws ec2 describe-key-pairs --filters "$F" --query 'KeyPairs[].KeyName' --output text); do
  aws ec2 delete-key-pair --key-name "$key" >/dev/null
done
rm -f "$HOME/.ssh/$TAG.pem"

left=$(
  aws ec2 describe-instances --filters "$F" "Name=instance-state-name,Values=pending,running,stopping,stopped" --query 'Reservations[].Instances[].InstanceId' --output text
  aws ec2 describe-volumes --filters "$F" --query 'Volumes[].VolumeId' --output text
  aws ec2 describe-security-groups --filters "$F" --query 'SecurityGroups[].GroupId' --output text
  aws ec2 describe-key-pairs --filters "$F" --query 'KeyPairs[].KeyName' --output text
)
if [ -n "$left" ]; then echo "STILL PRESENT in $AWS_REGION: $left"; exit 1; fi
echo "Nothing tagged Project=$TAG is left in $AWS_REGION."
