#!/bin/bash
# EC2 Setup Script for NSE Swing Trader
# Instance: t3.micro, Ubuntu 22.04 LTS, ap-south-1 (Mumbai)
# Run as: sudo bash setup_ec2.sh

set -euo pipefail

echo "=== NSE Swing Trader - EC2 Setup ==="

# Update system
echo "Updating system packages..."
apt-get update && apt-get upgrade -y

# Install Python 3.11
echo "Installing Python 3.11..."
apt-get install -y software-properties-common
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update
apt-get install -y python3.11 python3.11-venv python3.11-dev python3-pip

# Install system dependencies
echo "Installing system dependencies..."
apt-get install -y git curl sqlite3 unzip htop

# Create app user
echo "Creating app user..."
useradd -m -s /bin/bash nsetrader || echo "User already exists"

# Setup project directory
echo "Setting up project..."
su - nsetrader << 'USEREOF'
cd /home/nsetrader

# Clone or create project directory
mkdir -p projects/nse-swing-trader
cd projects/nse-swing-trader

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies (assumes pyproject.toml is already present)
if [ -f pyproject.toml ]; then
    pip install --upgrade pip
    pip install -e ".[dev]"
fi

# Create data and log directories
mkdir -p data/models logs

# Setup .env from example if not exists
if [ ! -f .env ] && [ -f .env.example ]; then
    cp .env.example .env
    echo "IMPORTANT: Edit .env with your credentials!"
fi

# Initialize database
if [ -f scripts/setup_db.py ]; then
    python scripts/setup_db.py
fi

USEREOF

# Setup cron jobs
echo "Setting up cron jobs..."
CRON_FILE="/etc/cron.d/nse-swing-trader"
PROJECT_DIR="/home/nsetrader/projects/nse-swing-trader"
PYTHON="${PROJECT_DIR}/.venv/bin/python"
LOG_DIR="${PROJECT_DIR}/logs"

cat > ${CRON_FILE} << EOF
# NSE Swing Trader Cron Schedule
# All times in IST (server is in ap-south-1 Mumbai)
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# 4:00 PM IST Mon-Fri: Main daily run
0 16 * * 1-5 nsetrader cd ${PROJECT_DIR} && ${PYTHON} scripts/daily_run.py >> ${LOG_DIR}/daily_run.log 2>&1

# 9:30 AM IST Mon-Fri: Check AMO fills, place GTT stops
30 9 * * 1-5 nsetrader cd ${PROJECT_DIR} && ${PYTHON} scripts/morning_sync.py >> ${LOG_DIR}/morning_sync.log 2>&1

# Every 6 hours: Health check
0 */6 * * * nsetrader cd ${PROJECT_DIR} && ${PYTHON} -c "from src.monitoring.health_check import HealthChecker; HealthChecker().check_all()" >> ${LOG_DIR}/health_check.log 2>&1

# Saturday 10 AM: Refresh stock universe
0 10 * * 6 nsetrader cd ${PROJECT_DIR} && ${PYTHON} -c "from src.auth.kite_auth import KiteAuthenticator; from src.data.universe import UniverseSelector; kite=KiteAuthenticator().get_kite(); UniverseSelector(kite).refresh()" >> ${LOG_DIR}/universe.log 2>&1

# 1st of month 5 PM: Retrain ML model
0 17 1 * * nsetrader cd ${PROJECT_DIR} && ${PYTHON} scripts/train_models.py >> ${LOG_DIR}/train_models.log 2>&1
EOF

chmod 644 ${CRON_FILE}

# Setup log rotation
echo "Setting up log rotation..."
cat > /etc/logrotate.d/nse-swing-trader << EOF
/home/nsetrader/projects/nse-swing-trader/logs/*.log {
    daily
    rotate 30
    compress
    delaycompress
    missingok
    notifempty
    create 644 nsetrader nsetrader
}
EOF

# Firewall setup
echo "Configuring firewall..."
ufw allow OpenSSH
ufw --force enable

# Set timezone to IST
echo "Setting timezone to IST..."
timedatectl set-timezone Asia/Kolkata

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "1. Edit /home/nsetrader/projects/nse-swing-trader/.env with your credentials"
echo "2. Deploy project code to /home/nsetrader/projects/nse-swing-trader/"
echo "3. Run: su - nsetrader && cd projects/nse-swing-trader && source .venv/bin/activate"
echo "4. Run: python scripts/setup_db.py"
echo "5. Run: python scripts/backfill_data.py"
echo "6. Verify cron: cat /etc/cron.d/nse-swing-trader"
echo "7. Assign Elastic IP and whitelist in Kite Connect developer portal"
echo ""
