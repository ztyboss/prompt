#!/bin/bash
# Source this file to set up API environment
# Usage: source setup_proxy.sh

export HTTP_PROXY='socks5://127.0.0.1:10808'
export HTTPS_PROXY='socks5://127.0.0.1:10808'
export ALL_PROXY='socks5://127.0.0.1:10808'
export OPENAI_API_KEY='YOUR_OPENAI_API_KEY_HERE'

echo "Environment configured for OpenAI API via proxy"
