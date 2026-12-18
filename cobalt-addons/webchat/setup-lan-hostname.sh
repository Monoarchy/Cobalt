#!/usr/bin/env bash
set -euo pipefail

# Exposes Cobalt WebChat (:8084) on port 80 at a LAN mDNS hostname (default: chat.debian.local).
# Usage: sudo ./setup-lan-hostname.sh [hostname] [webchat_port]

HOSTNAME_LOCAL="${1:-chat.debian.local}"
WEBCHAT_PORT="${2:-8084}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo $0 ${HOSTNAME_LOCAL} ${WEBCHAT_PORT}" >&2
  exit 1
fi

if [[ "${HOSTNAME_LOCAL}" != *.local ]]; then
  echo "Hostname must end with .local (got: ${HOSTNAME_LOCAL})" >&2
  exit 1
fi

# Detect primary LAN IPv4 address and subnet
LAN_IF="$(ip -4 route show default | awk '{print $5; exit}')"
LAN_CIDR="$(ip -4 -o addr show dev "${LAN_IF}" scope global | awk '{print $4; exit}')"
LAN_IP="${LAN_CIDR%%/*}"

if [[ -z "${LAN_IP}" ]]; then
  echo "Could not detect primary LAN IPv4 address." >&2
  exit 1
fi

# Derive /24 LAN subnet for UFW rule (fallback to exact /24 of LAN_IP)
LAN_SUBNET="$(echo "${LAN_IP}" | awk -F. '{printf "%s.%s.%s.0/24", $1, $2, $3}')"

echo "[1/4] Publishing ${HOSTNAME_LOCAL} -> ${LAN_IP} via Avahi (/etc/avahi/hosts) & /etc/hosts..."
touch /etc/avahi/hosts
grep -vE "[[:space:]]${HOSTNAME_LOCAL}(\$|[[:space:]])" /etc/avahi/hosts > /etc/avahi/hosts.tmp || true
echo "${LAN_IP} ${HOSTNAME_LOCAL}" >> /etc/avahi/hosts.tmp
mv /etc/avahi/hosts.tmp /etc/avahi/hosts
systemctl reload-or-restart avahi-daemon

grep -vE "[[:space:]]${HOSTNAME_LOCAL}(\$|[[:space:]])" /etc/hosts > /etc/hosts.tmp || true
echo "${LAN_IP} ${HOSTNAME_LOCAL}" >> /etc/hosts.tmp
mv /etc/hosts.tmp /etc/hosts

echo "[2/4] Creating systemd socket proxy (port 80 -> 127.0.0.1:${WEBCHAT_PORT})..."
cat > /etc/systemd/system/cobalt-webchat-http.socket <<EOF
[Unit]
Description=Cobalt WebChat LAN HTTP Socket (port 80)

[Socket]
ListenStream=0.0.0.0:80

[Install]
WantedBy=sockets.target
EOF

cat > /etc/systemd/system/cobalt-webchat-http.service <<EOF
[Unit]
Description=Cobalt WebChat LAN HTTP Proxy (80 -> 127.0.0.1:${WEBCHAT_PORT})
After=network.target

[Service]
ExecStart=/usr/lib/systemd/systemd-socket-proxyd 127.0.0.1:${WEBCHAT_PORT}
EOF

systemctl daemon-reload
systemctl enable --now cobalt-webchat-http.socket

echo "[3/4] Allowing LAN (${LAN_SUBNET}) access to ports 80/tcp and ${WEBCHAT_PORT}/tcp in UFW..."
if command -v ufw >/dev/null 2>&1; then
  ufw allow from "${LAN_SUBNET}" to any port 80 proto tcp comment "Cobalt WebChat LAN (HTTP)" >/dev/null
  ufw allow from "${LAN_SUBNET}" to any port "${WEBCHAT_PORT}" proto tcp comment "Cobalt WebChat LAN" >/dev/null
fi

echo "[4/4] Done!"
echo "  LAN URL : http://${HOSTNAME_LOCAL}"
echo "  Target  : 127.0.0.1:${WEBCHAT_PORT} (make sure WebChat is running: cobalt-server -a webchat -start)"
echo "  Verify  : curl -I http://${HOSTNAME_LOCAL}/health"
