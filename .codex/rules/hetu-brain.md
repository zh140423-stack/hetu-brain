# Hetu Brain 集成规则

在河图工作目录下，每次会话必须加载 Hetu Brain 记忆和路由。

## 自动化流程

1. 收到用户消息 → `brain.py route '<msg>'` → 获取认知模式
2. 根据认知模式调整回答风格
3. 回答后如有新发现 → `brain.py memorize ...`
4. 学习到新模式 → `brain.py strategy learn ...`

## 目标

- 跨会话记忆不丢失
- 每次回答都根据问题类型自动选择最优认知模式
- 系统越用越聪明
