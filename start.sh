#!/bin/bash
# Prompt-R1 一键启动脚本
# Usage: ./start.sh [test|eval|train]

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Prompt-R1 启动脚本${NC}"
echo -e "${GREEN}========================================${NC}"

# 检查环境变量
check_env() {
    if [ -z "$OPENAI_API_KEY" ]; then
        echo -e "${RED}错误: OPENAI_API_KEY 未设置${NC}"
        echo "请运行: export OPENAI_API_KEY='your-api-key'"
        exit 1
    fi
    echo -e "${GREEN}✓ API Key 已配置${NC}"
}

# 设置代理 (如果需要)
setup_proxy() {
    if [ -f "./proxy/xray" ]; then
        echo -e "${YELLOW}启动代理服务...${NC}"
        cd proxy && ./xray run -c config.json &
        sleep 2
        cd ..
        export HTTP_PROXY='socks5://127.0.0.1:10808'
        export HTTPS_PROXY='socks5://127.0.0.1:10808'
        export ALL_PROXY='socks5://127.0.0.1:10808'
        echo -e "${GREEN}✓ 代理已启动${NC}"
    fi
}

# 快速测试
run_test() {
    echo -e "${YELLOW}运行快速测试...${NC}"
    python run_e2e_test.py
}

# 完整评估
run_eval() {
    echo -e "${YELLOW}运行完整评估...${NC}"
    echo "数据集: dataset/train_data/train.parquet (40,960 samples)"
    echo "K samples: 4"
    echo ""
    python run_full_dataset.py --k 4 --max-samples 0 --checkpoint-freq 100
}

# 小规模评估
run_eval_small() {
    echo -e "${YELLOW}运行小规模评估 (100 samples)...${NC}"
    python run_full_dataset.py --k 4 --max-samples 100 --checkpoint-freq 20
}

# 训练
run_train() {
    echo -e "${YELLOW}启动 GRPO 训练...${NC}"
    bash run_prompt-R1.sh
}

# 算子训练
run_operator_train() {
    echo -e "${YELLOW}启动算子选择器训练...${NC}"
    bash run_operator_training.sh
}

# 显示帮助
show_help() {
    echo "用法: ./start.sh [命令]"
    echo ""
    echo "可用命令:"
    echo "  test        - 运行快速端到端测试 (10个问题)"
    echo "  eval        - 运行完整数据集评估 (40,960 samples)"
    echo "  eval-small  - 运行小规模评估 (100 samples)"
    echo "  train       - 启动 GRPO 训练"
    echo "  op-train    - 启动算子选择器训练"
    echo "  help        - 显示此帮助信息"
    echo ""
    echo "环境变量:"
    echo "  OPENAI_API_KEY  - OpenAI API 密钥 (必需)"
    echo "  HTTP_PROXY      - HTTP 代理 (可选)"
    echo ""
    echo "示例:"
    echo "  export OPENAI_API_KEY='sk-xxx'"
    echo "  ./start.sh test"
}

# 主函数
main() {
    case "${1:-help}" in
        test)
            check_env
            setup_proxy
            run_test
            ;;
        eval)
            check_env
            setup_proxy
            run_eval
            ;;
        eval-small)
            check_env
            setup_proxy
            run_eval_small
            ;;
        train)
            check_env
            setup_proxy
            run_train
            ;;
        op-train)
            check_env
            setup_proxy
            run_operator_train
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            echo -e "${RED}未知命令: $1${NC}"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
