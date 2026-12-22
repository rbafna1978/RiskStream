#!/usr/bin/env bash
# Create the public demo on AWS: one EC2 instance running Docker Compose.
# Everything is tagged Project=riskstream-demo; deploy/aws/down.sh removes all of it.
#
#   REGION=us-east-1 deploy/aws/up.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export AWS_REGION=${REGION:-us-east-1} AWS_DEFAULT_REGION=${REGION:-us-east-1} AWS_PAGER=""
TAG=riskstream-demo
TYPE=${INSTANCE_TYPE:-t4g.small}
DISK_GB=20
KEY=$HOME/.ssh/$TAG.pem

command -v aws >/dev/null || { echo "Install the AWS CLI first: brew install awscli"; exit 1; }
aws sts get-caller-identity --query Account --output text >/dev/null
[ -f deploy/seed/db.sql.gz ] || { echo "Run deploy/export_seed.sh first"; exit 1; }
existing=$(aws ec2 describe-instances --filters "Name=tag:Project,Values=$TAG" \
  "Name=instance-state-name,Values=pending,running,stopping,stopped" --query 'Reservations[].Instances[].InstanceId' --output text)
[ -z "$existing" ] || { echo "Already deployed ($existing). Run deploy/aws/down.sh first."; exit 1; }

cat <<MSG
About to create in $AWS_REGION:
  1 x $TYPE instance, 1 x ${DISK_GB} GB gp3 disk, 1 x public IPv4 address, 1 security group, 1 key pair
These cost money unless your free tier or credits cover them. See deploy/README.md.
MSG
read -r -p "Type 'create' to continue: " answer
[ "$answer" = create ] || { echo "Nothing created."; exit 1; }
trap 'echo "Failed. Run deploy/aws/down.sh to remove anything that was created."' ERR

tags() { echo "ResourceType=$1,Tags=[{Key=Project,Value=$TAG},{Key=Name,Value=$TAG}]"; }

rm -f "$KEY"
(umask 077; aws ec2 create-key-pair --key-name $TAG --key-type ed25519 \
  --tag-specifications "$(tags key-pair)" --query KeyMaterial --output text >"$KEY")

VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --group-name $TAG --description "RiskStream demo" --vpc-id "$VPC" \
  --tag-specifications "$(tags security-group)" --query GroupId --output text)
MY_IP=$(curl -fsS https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions \
  "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$MY_IP/32}]" \
  "IpProtocol=tcp,FromPort=80,ToPort=80,IpRanges=[{CidrIp=0.0.0.0/0}]" \
  "IpProtocol=tcp,FromPort=443,ToPort=443,IpRanges=[{CidrIp=0.0.0.0/0}]" >/dev/null

ARCH=$(aws ec2 describe-instance-types --instance-types "$TYPE" \
  --query 'InstanceTypes[0].ProcessorInfo.SupportedArchitectures[0]' --output text)
[ "$ARCH" = x86_64 ] && ARCH=amd64
AMI=${AMI:-$(aws ssm get-parameter --query Parameter.Value --output text \
  --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/$ARCH/hvm/ebs-gp3/ami-id")}

# "standard" credits throttle the CPU instead of billing for bursts. IMDSv2 with one hop
# keeps containers away from instance metadata. The instance gets no IAM role.
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name $TAG \
  --security-group-ids "$SG" --associate-public-ip-address --credit-specification CpuCredits=standard \
  --metadata-options HttpTokens=required,HttpPutResponseHopLimit=1 \
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}" \
  --user-data file://deploy/aws/user-data.sh \
  --tag-specifications "$(tags instance)" "$(tags volume)" \
  --query 'Instances[0].InstanceId' --output text)
echo "Instance $ID starting"
aws ec2 wait instance-running --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
[ -z "${PROVISION_ONLY:-}" ] || { echo "$IP"; exit 0; }

remote() { ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 "ubuntu@$IP" "$@"; }
echo "Waiting for $IP to finish installing Docker"
for _ in $(seq 60); do remote test -f /var/lib/riskstream-ready 2>/dev/null && break; sleep 5; done
remote test -f /var/lib/riskstream-ready

# Tracked files plus the seed. Never .env or anything else untracked.
{ git ls-files; ls deploy/seed/*; } | COPYFILE_DISABLE=1 tar czf - -T - |
  remote 'mkdir -p riskstream && tar xzf - -C riskstream'
remote "cd riskstream && SITE_HOST=${IP//./-}.sslip.io deploy/start.sh"

HOST=${IP//./-}.sslip.io
echo "Dashboard: https://$HOST   API docs: https://$HOST/docs   Shell: ssh -i $KEY ubuntu@$IP"
