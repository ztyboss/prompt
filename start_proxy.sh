#!/bin/bash
# Operator Selection Meta-Learning - Start Script
# This script starts the proxy and sets up the environment for API calls

cd /HSS/zty/ZTY/r2_prompt/Prompt-R1/proxy

# Kill existing xray if running
pkill -9 -f 'xray run' 2>/dev/null

# Start xray proxy
echo "Starting Xray proxy..."
./xray run -c config.json > xray.log 2>&1 &
sleep 2

# Check if running
if pgrep -f 'xray run' > /dev/null; then
    echo "✓ Proxy started on port 10808"
else
    echo "✗ Failed to start proxy. Check xray.log"
    exit 1
fi

# Export environment variables
export HTTP_PROXY='socks5://127.0.0.1:10808'
export HTTPS_PROXY='socks5://127.0.0.1:10808'
export ALL_PROXY='socks5://127.0.0.1:10808'
export OPENAI_API_KEY='YOUR_OPENAI_API_KEY_HERE'

echo "✓ Environment configured"
echo ""
echo "Proxy: $HTTP_PROXY"
echo "API Key: ${OPENAI_API_KEY:0:20}..."
echo ""
echo "To use in a new shell, run:"
echo "  source /HSS/zty/ZTY/r2_prompt/Prompt-R1/setup_proxy.sh"
